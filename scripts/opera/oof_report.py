"""Prefix auxiliary names to avoid the legacy generator-only sections."""
import sys
from oof_run import report,D,LABEL,TAGS

def render(root,name,tags,labels):
    directory=root/name
    if (directory/'report/summary.md').exists():
        raise FileExistsError(directory)
    aliases=[]
    for k in tags:
        if (directory/k/'validation_window/all_results.json').exists():
            from mech_run import REF
            checkpoint=directory/k/"best.pt"
            if not checkpoint.exists():
                checkpoint.symlink_to(REF[name]/"best.pt")
            assert checkpoint.resolve()==(REF[name]/"best.pt").resolve()
            alias='aux_'+k
            link=directory/alias
            if not link.exists():
                link.symlink_to(directory/k,target_is_directory=True)
            assert link.resolve()==(directory/k).resolve()
            aliases.append(alias)
            labels[alias]=labels[k]
    report(root,name,aliases,labels)

if __name__=='__main__':
    render(D,sys.argv[1],TAGS,LABEL.copy())
