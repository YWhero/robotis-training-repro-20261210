"""Keep the tmux status bar's remaining-time estimate visible and refreshed."""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import time

from eta_status import status

HERO=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--socket',required=True,type=Path)
    parser.add_argument('--run-root',required=True,type=Path)
    parser.add_argument('--interval',type=int,default=10)
    args=parser.parse_args()
    socket=args.socket.resolve()
    root=args.run_root.resolve()
    if not socket.is_relative_to(HERO/'.tmux') or not root.is_relative_to(HERO):
        raise ValueError('ETA paths must be inside hero')
    if args.interval<5:raise ValueError('ETA interval too short')
    previous=None
    while True:
        try:label='ETA '+status(root)
        except (OSError,ValueError,KeyError,TypeError):label='ETA pending'
        if label!=previous:
            result=subprocess.run(['tmux','-S',str(socket),'set-option','-g','status-right',label],
                                  capture_output=True,text=True)
            if result.returncode:raise RuntimeError(result.stderr.strip())
            print(datetime.now().astimezone().isoformat(timespec='seconds'),label,flush=True)
            previous=label
        if 'upload/cleanup complete' in label:return
        time.sleep(args.interval)

if __name__=='__main__':main()
