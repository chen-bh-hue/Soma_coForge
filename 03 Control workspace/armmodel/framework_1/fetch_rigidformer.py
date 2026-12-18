"""Fetch the RigidFormer authors' source at a recorded Git commit."""
import json
import urllib.request
from pathlib import Path
from framework_1.oracle import ROOT

BASE="https://api.github.com/repos/Frank-ZY-Dou/Dynamics-Modeling"
COMMIT="541a93aac4368e73883e86a51f31a7add6bde059"


def get(url):
    request=urllib.request.Request(url,headers={"User-Agent":"framework-1-research"})
    with urllib.request.urlopen(request,timeout=60) as response:
        return response.read()


def main():
    commit=COMMIT
    tree=json.loads(get(BASE+"/git/trees/"+commit+"?recursive=1"))
    if tree.get("truncated"):
        raise RuntimeError("Repository tree truncated")
    root=ROOT/"framework_1/vendor/rigidformer_authors"
    root.mkdir(parents=True,exist_ok=True)
    for item in tree["tree"]:
        name=item["path"]
        if item["type"]!="blob" or not (name.startswith("RigidFormer/src/") and name.endswith(".py")
            or name=="RigidFormer/LICENSE"):
            continue
        relative=Path(name).relative_to("RigidFormer")
        path=root/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(get("https://raw.githubusercontent.com/Frank-ZY-Dou/Dynamics-Modeling/"+commit+"/"+name))
    (root/"SOURCE.json").write_text(json.dumps(dict(repository=BASE,commit=commit),indent=2))
    print(commit)


if __name__=="__main__":
    main()
