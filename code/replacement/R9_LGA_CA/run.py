import subprocess,sys
from pathlib import Path
p=Path(__file__).resolve()
raise SystemExit(subprocess.call([sys.executable,str(p.parent.parent/'run_queue.py'),'--sandboxes',p.parent.name,*sys.argv[1:]]))
