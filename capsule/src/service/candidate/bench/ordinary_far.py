from bench.ranked_far import *
def measure(start,pre,post,final,counts,snapshot):
    before=admission(start)
    builds=admission(final)
    counts_by_time=[before,admission(pre),admission(post),builds]
    need(sorted(counts_by_time)==counts_by_time and counts_by_time[-2]==builds)
    actual=list(map(int,delta(REAL,pre,post,final)))
    offers=counts['full_offers']
    parts=delta(SNAPSHOT,pre,post,final)
    need(len(parts)==(len(offers) if snapshot else 0))
    expected=[]
    hits=0
    for j,offer in enumerate(offers):
        _,_,_,n,_,total,offset,captured=offer
        if snapshot:
            e=json.loads(parts[j])
            need((offset,n,total)==(e['start'],e['rows'],e['total'])
                 and e['status'] in ('hit','fill','pressure','budget','bypass'))
            if e['status']=='hit':
                hits+=1
                continue
        if 1024<=n<=12288:
            need(captured==0)
            expected.append(n)
    need(actual==[n for n in expected for _ in range(8)] and len(offers)==counts['single_prefills'])
    # A second key is not a free win. It must be counted in the real elapsed time.
    return dict(short_calls=sum(n<4096 for n in actual),eligible_chunks=len(expected),rows=sum(expected),global_calls=len(actual),
                skipped_snapshot_chunks=hits,startup_builds=before,
                measured_builds=builds-counts_by_time[1],all_builds=builds)

def audit(folder,counts,snapshot):
    return measure(*((folder/(key+'.log')).read_text()
                     for key in ('service.startup','before','after','server')),counts,snapshot)
