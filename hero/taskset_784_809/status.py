import sys
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from common import write

if __name__=='__main__':
    write(Path(sys.argv[1])/'pipeline_status.json',{'phase':sys.argv[2],
        'updated_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat()})
