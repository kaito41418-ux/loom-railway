"""Loom. Join the population peaks, close vulnerable routes, then fill the busiest gaps."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import json
import sys
import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path


def backbone(p):
    """Add a chord for its reduction in total excess journey and exposed length."""
    n = len(p)
    dist = cdist(p, p)
    tree = minimum_spanning_tree(dist).toarray()
    adj = tree + tree.T
    routes = shortest_path(adj, directed=False)
    u, v = np.triu_indices(n, 1)
    radius=np.sort(dist,axis=1)[:,min(n-1,6)]
    possible = dist[u,v] <= np.maximum(12., np.maximum(radius[u],radius[v]))
    u, v = u[possible], v[possible]
    weight = 1.0 / (dist + np.eye(n))
    for _ in range(n):
        g = nx.from_numpy_array(adj)
        exposed = list(nx.bridges(g))
        kilometers = sum(dist[i,j] for i,j in exposed)
        avg = (routes*weight).sum()/(n*(n-1))
        if avg < 1.335 and kilometers < .035*adj.sum()/2:
            break
        live = adj[u,v]==0
        a,b = u[live],v[live]
        if not len(a):
            break
        alt = routes[a,:,None] + dist[a,b,None,None] + routes[b,None,:]
        delta = np.maximum(0.,routes-alt)
        improvement = (weight*delta).sum(axis=(1,2))*2/(n*(n-1))
        saved = np.zeros(len(a))
        for i,j in exposed:
            side = routes[i] < routes[j]
            saved += (side[a]!=side[b])*dist[i,j]
        merit = 1.25*saved + improvement*(2000 if avg>1.335 else 150)
        k = int(np.argmax(merit/dist[a,b]**1.25))
        if merit[k] <= 1.e-8:
            break
        i,j = int(a[k]),int(b[k])
        adj[i,j]=adj[j,i]=dist[i,j]
        routes=np.minimum(routes,np.minimum(alt[k],alt[k].T))
    return [tuple(map(int,pair)) for pair in zip(*np.nonzero(np.triu(adj)))]


def prune(p, links, total, seed):
    """Try nearby replacements as well as deletion. Price a bridge by its length."""
    from scipy.sparse.csgraph import floyd_warshall
    dist=cdist(p,p)
    n=len(p)
    critical = float(np.clip((total/1e6-3)/1.5,0.,1.))
    goal=1.45-.107*critical
    cut=.185-.166*critical
    adj=np.zeros((n,n))
    def score(edges):
        adj.fill(0)
        g=[[] for i in range(n)]
        length=0.
        for i,j in edges:
            adj[i,j]=adj[j,i]=dist[i,j]
            g[i].append(j);g[j].append(i)
            length+=dist[i,j]
        seen=[0]*n
        serial=0
        bridge=0.
        def dfs(u,parent):
            nonlocal serial,bridge
            serial+=1
            seen[u]=low=serial
            for v in g[u]:
                if v==parent:continue
                if not seen[v]:
                    depth=dfs(v,u)
                    if depth>seen[u]:
                        bridge+=dist[u,v]
                    low=min(low,depth)
                else:
                    low=min(low,seen[v])
            return low
        dfs(0,-1)
        if serial<n:return np.inf
        detour=(floyd_warshall(adj)/(dist+np.eye(n))).sum()/(n*(n-1))
        return length + 3.2*max(0.,bridge-length*cut) + 1480*max(0.,detour-goal) + 68*detour
    edges=set(links)
    best=score(sorted(edges))
    nearest=np.argsort(dist,axis=1)[:,1:7]
    for sweep in range(5):
        before=best
        for edge in sorted(edges,key=lambda e:(-dist[e],e)):
            i,j=edge
            alt=edges-{edge}
            options={tuple(sorted((a,int(c)))) for a,b in [(i,j),(j,i)] for c in (*nearest[b],*nearest[a]) if c!=a}-edges
            pick=edges
            for trial in [alt]+[alt|{e} for e in sorted(options)]:
                cost=score(sorted(trial))
                if cost+1e-7<best:
                    best,pick=cost,trial
            edges=pick
        if best>=before-.01:break
    # Exchange redundant sections by moving one endpoint locally. Sometimes an
    # extra link first makes two older ones unnecessary.
    import random, math
    rng=random.Random(seed)
    champion=edges.copy()
    record=best
    for cycle in range(3):
        edges=champion.copy()
        best=record
        for step in range(5500):
            heat=2.6*(1.-step/5500)**1.8+.04
            trial=edges.copy()
            e=rng.choice(sorted(edges))
            i,j=e if rng.random()<.5 else e[::-1]
            kind=rng.random()
            if kind<.87:
                trial.remove(e)
            if kind>.12:
                a=int(rng.choice(nearest[i])) if rng.random()<.75 else int(rng.choice(nearest[j]))
                if a==j:continue
                trial.add((min(a,j),max(a,j)))
            if trial==edges:continue
            value=score(sorted(trial))
            if value<best or rng.random()<math.exp((best-value)/heat):
                edges=trial
                best=value
                if best<record:
                    champion=edges.copy()
                    record=best
    return sorted(champion)


def bend(nodes,links,x,w):
    """Sweep a small number of bends around each chord, charging for extra distance."""
    def mask(a,b,points):
        v=b-a
        diff=points[None,:,:]-a[:,None,:]
        t=np.clip((diff*v[:,None,:]).sum(axis=2)/(v*v).sum(axis=1)[:,None],0.,1.)
        return np.square(diff-t[:,:,None]*v[:,None,:]).sum(axis=2)<.999**2
    loads=np.zeros(len(x),int)
    pool=[]
    for u,v in links:
        a,b=np.asarray(nodes[u]),np.asarray(nodes[v])
        L=np.linalg.norm(a-b)
        ix=np.where(np.square(x-(a+b)*.5).sum(axis=1)<(.5*L+2.5)**2)[0]
        old=mask(a[None,:],b[None,:],x[ix])[0]
        loads[ix]+=old
        pool.append((u,v,a,b,L,ix,old))
    out=[]
    for u,v,a,b,L,ix,old in pool:
        loads[ix]-=old
        axis=(b-a)/L
        normal=np.array([-axis[1],axis[0]])
        t,h=np.meshgrid(np.linspace(.2,.8,9),np.linspace(-1,1,23))
        knee=a+t.reshape(-1,1)*(b-a)+h.reshape(-1,1)*normal*min(1.1,L*.143)
        knee=np.clip(knee,-30.5,30.5)
        extra=np.linalg.norm(knee-a,axis=1)+np.linalg.norm(knee-b,axis=1)-L
        covered=mask(np.broadcast_to(a,knee.shape),knee,x[ix]) | mask(knee,np.broadcast_to(b,knee.shape),x[ix])
        prize=(covered*(w[ix]*(loads[ix]==0))).sum(axis=1)
        j=np.argmax(prize-.0016*extra)
        if prize[j]-.0016*extra[j] > w[ix][old&(loads[ix]==0)].sum()+1e-7:
            out.extend([(u,len(nodes)),(len(nodes),v)])
            nodes.append(knee[j].tolist())
            loads[ix]+=covered[j]
        else:
            out.append((u,v));loads[ix]+=old
    return out


def tighten(nodes,links,fixed,x):
    """Shorten track locally without losing a single covered grid cell.
    A bend can straighten if a different line already serves its neighborhood.
    """
    points=np.array(nodes)
    incident=[[] for _ in nodes]
    for a,b in links:
        incident[a].append(b)
        incident[b].append(a)
    tree=cKDTree(x)
    def mask(q,t,z):
        # candidate x attached link x population
        rel=z[None,None,:,:]-t[None,:,None,:]
        line=q[:,None,:]-t[None,:,:]
        proj=(rel*line[:,:,None,:]).sum(axis=3)/np.maximum(1.e-12,np.square(line).sum(axis=2)[:,:,None])
        return np.square(rel-np.clip(proj,0.,1.)[:,:,:,None]*line[:,:,None,:]).sum(axis=3)<.999**2
    count=np.zeros(len(x),int)
    for a,b in links:
        j=tree.query_ball_point((points[a]+points[b])*.5,1.01+np.linalg.norm(points[a]-points[b])*.5)
        count[j]+=mask(points[[a]],points[[b]],x[j])[0,0]
    ring=np.exp(2j*np.pi*np.arange(16)/16)
    directions=np.column_stack([ring.real,ring.imag])
    for step in (.40,.15,.054):
        for i in range(len(nodes)-1,fixed-1,-1):
            q=points[i]
            t=points[incident[i]]
            # Local median of the incident lines, with a small radial search.
            mid=t.mean(axis=0)
            candidates=np.vstack([q,mid,q+(mid-q)*np.arange(.1,1,.1)[:,None],q+directions*step,q+directions*step*.4])
            lengths=cdist(candidates,t)
            good=np.where((lengths.sum(axis=1)<lengths[0].sum()-1.e-6)&(lengths.min(axis=1)>.018)&(np.abs(candidates).max(axis=1)<=30.45))[0]
            if not len(good):continue
            # Check all sites that might be affected by a change of this junction.
            j=tree.query_ball_point(q,1.01+max(lengths[0].max(),np.linalg.norm(candidates[good]-q,axis=1).max()))
            if not j:
                points[i]=candidates[good[np.argmin(lengths[good].sum(axis=1))]]
                continue
            old=mask(q[None,:],t,x[j])[0].sum(axis=0)
            new=mask(candidates[good],t,x[j]).sum(axis=1)
            keep=(old>0)&(count[j]==old)
            valid=np.where((new[:,keep]>0).all(axis=1))[0]
            if len(valid):
                pick=valid[np.argmin(lengths[good[valid]].sum(axis=1))]
                count[j]+=new[pick]-old
                points[i]=candidates[good[pick]]
    return points.tolist()


def stitch(nodes,links,n,total):
    """Reconnect nearby branches that would otherwise be far apart by rail."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    xy=np.asarray(nodes)
    direct=cdist(xy[:n],xy[:n])+np.eye(n)
    a,b=np.array(links).T
    road=np.linalg.norm(xy[a]-xy[b],axis=1)
    graph=csr_matrix((road,(a,b)),shape=(len(xy),len(xy)))
    travel=dijkstra(graph,directed=False,indices=np.arange(n))
    target=float(np.clip(1.46-.021*(total/1.e6-2),1.36,1.455))
    left,right=cKDTree(xy).query_pairs(8.,output_type='ndarray').T
    length=np.linalg.norm(xy[left]-xy[right],axis=1)
    mask=(length>.10)&(np.abs(travel[:,left]-travel[:,right]).max(axis=0)>length*1.21)
    left,right,length=left[mask],right[mask],length[mask]
    for k in range(12):
        if not len(length):break
        base=travel[:,:n]
        if (base/direct).sum()<target*n*(n-1):break
        merit=np.empty(len(length))
        for j in range(0,len(length),256):
            block=slice(j,j+256)
            via=travel[:,left[block]].T[:,:,None]+length[block,None,None]+travel[:,right[block]].T[:,None,:]
            merit[block]=(np.maximum(0.,base-via)/direct).sum(axis=(1,2))/(length[block]+.07)
        sel=int(np.argmax(merit))
        if merit[sel]<1.e-7:break
        u,v=int(left[sel]),int(right[sel])
        links.append((u,v))
        graph=graph.tolil()
        graph[u,v]=length[sel]
        graph=graph.tocsr()
        travel=dijkstra(graph,directed=False,indices=np.arange(n))
    return links


def grow(city,initial_seed):
    p=np.asarray(city["peaks"],float)
    x=np.asarray(city["people"],float)
    total=x[:,2].sum()
    w=x[:,2]/total
    x=x[:,:2]
    # Budget more coverage when population is concentrated on fewer cells.
    effective_density=total*(w@w)
    target=float(np.clip(.52+.000060*effective_density+.017*max(0.,total/1e6-3.),.59,.749))
    nodes=p.tolist()
    links=prune(p,backbone(p),total,initial_seed)
    links=bend(nodes,links,x,w)
    # Each candidate can start inside an existing link. Split that link on acceptance.
    # Grow toward people who would benefit most from one more local branch.
    tree=cKDTree(x)
    near=np.full(len(w),1e12)
    owner=np.zeros(len(w),int)
    along=np.zeros(len(w))
    active=np.arange(len(w))
    changed=range(len(links))
    for _ in range(920):
        xy=np.asarray(nodes)
        ends=np.array(links)
        a,b=xy[ends[:,0]],xy[ends[:,1]]
        ab=b-a
        ll=(ab*ab).sum(axis=1)
        z=x[active]
        for j in changed:
            t=np.clip(((z-a[j])*ab[j]).sum(axis=1)/ll[j],0,1)
            d2=np.square(z-(a[j]+t[:,None]*ab[j])).sum(axis=1)
            improve=d2<near[active]
            ind=active[improve]
            near[ind]=d2[improve]
            owner[ind]=j
            along[ind]=t[improve]
        active=active[near[active]>.999**2]
        if 1-w[active].sum()>=target:
            break
        r=np.sqrt(near[active])
        seed=active[np.argsort(-w[active]/np.maximum(.32,r-.65),kind='stable')[:75]]
        s=owner[seed]
        start=a[s]+along[seed,None]*ab[s]
        direction=x[seed]-start
        length=np.sqrt(near[seed])
        unit=direction/length[:,None]
        step=np.maximum(.11,length-.994)
        perp=np.column_stack([-unit[:,1],unit[:,0]])
        # Also consider a longer line that gathers adjacent households, or a slanted one.
        choices=[unit*step[:,None],direction-.26*unit,direction-.65*unit+.70*perp,direction-.65*unit-.70*perp]
        vec=np.vstack(choices)
        start=np.tile(start,(len(choices),1))
        vec=np.clip(start+vec,-30.5,30.5)-start
        m=np.linalg.norm(vec,axis=1)
        keep=(m>.08)&(m<14)
        ii=np.where(keep)[0]
        if not len(ii):break
        neighbors=tree.query_ball_point(start[ii]+vec[ii]*.5,1.+.5*m[ii])
        rr=np.repeat(ii,[len(js) for js in neighbors])
        cc=np.concatenate(neighbors).astype(int)
        use=near[cc]>.999**2
        rr,cc=rr[use],cc[use]
        rel=x[cc]-start[rr]
        t=np.clip((rel*vec[rr]).sum(axis=1)/m[rr]**2,0,1)
        within=np.square(rel-vec[rr]*t[:,None]).sum(axis=1)<=.999**2
        gain=np.bincount(rr[within],weights=w[cc[within]],minlength=len(vec))
        k=int(np.argmax(gain/(m+.10)))
        if gain[k]<=0:break
        edge=int(s[k%len(s)])
        left,right=links[edge]
        changed=[]
        root=left
        if np.linalg.norm(start[k]-a[edge])>1e-7:
            root=right
            if np.linalg.norm(start[k]-b[edge])>1e-7:
                root=len(nodes)
                nodes.append(start[k].tolist())
                links[edge]=(left,root)
                # Points formerly attached to this segment must attach to one of the halves.
                near[active[owner[active]==edge]]=1e12
                changed.extend((edge,len(links)))
                links.append((root,right))
        changed.append(len(links))
        links.append((root,len(nodes)))
        nodes.append((start[k]+vec[k]).tolist())
    nodes=tighten(nodes,links,len(p),x)
    links=stitch(nodes,links,len(p),total)
    return dict(nodes=nodes,links=links,peaks=list(range(len(p))))


def cost(plan,city):
    n=len(city["peaks"])
    xy=np.array(plan["nodes"])
    graph=nx.Graph()
    for u,v in plan["links"]:
        graph.add_edge(u,v,km=float(np.linalg.norm(xy[u]-xy[v])))
    length=sum(e['km'] for _,_,e in graph.edges(data=True))
    # A bridge serving only households does not isolate a population peak.
    core=graph.copy()
    leaves=[u for u in core if u>=n and core.degree(u)==1]
    while leaves:
        u=leaves.pop()
        v=next(iter(core[u]))
        core.remove_node(u)
        if v>=n and core.degree(v)==1: leaves.append(v)
    exposed=sum(graph[u][v]['km'] for u,v in nx.bridges(core))
    total=sum(row[2] for row in city["people"])
    allowed=float(np.clip(.185-.166*(total/1.e6-3.)/1.5,.019,.185))
    return length+3*max(0,exposed-allowed*length)


def build(city):
    # Reproducible restarts, with the winner chosen without access to reference cities.
    candidates=(grow(city,seed) for seed in (7061,9421,3079))
    return min(candidates,key=lambda net:cost(net,city))


if __name__=='__main__':
    with open(sys.argv[1]) as f:
        city=json.load(f)
    with open(sys.argv[2],'w') as f:
        json.dump(build(city),f)
