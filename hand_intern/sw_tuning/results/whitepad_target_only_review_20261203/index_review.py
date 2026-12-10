from pathlib import Path
import csv,html,json,collections
from urllib.parse import urlencode
root=Path(__file__).resolve().parent
eps=list(csv.DictReader((root/'episodes.csv').open()))
windows={(int(r['task']),int(r['episode'])):r for r in csv.DictReader((root/'windows.csv').open())}
data=json.loads((root.parents[1]/'data/task905_943_whitepad_target_only_20261202/input_receipt.json').read_text())
jobs={(int(d['input'].split('Task_')[-1][:6]),m['episode_index']):m['source_job_id'] for d in data['datasets'] for m in d['masks']}
assert len(eps)==len(windows)==len(jobs)==174 and sum(int(r['frames']) for r in eps)==77860
cases={}
def add(t,episodes,note):
 for ep in episodes:cases.setdefault((t,ep),[]).append(('spike',note))
multi='트레이 위 별도 패드에도 마스크가 보임'
add(905,[1,3,6,7,8,16,17,19,22,34,47,53,54,55,56,58,78,83],multi)
add(943,[11,18,25,30,31,32,33,37,39,41,43,44,45,46,47,48,51,52,54,58,60,62,63,65,66,67,68,69,71,73,74,75,77,80,81,83,84,85,86],multi)
for t,ep,f,n in [
 (905,7,0,'작업 전 타깃과 뒤쪽 패드 동시 포함'),(905,26,300,'299·301과 달리 손에 든 패드와 트레이 패드 동시 포함'),(905,52,200,'199·201과 달리 그리퍼 뒤 트레이 패드에도 마스크'),(905,61,220,'219·221과 달리 그리퍼 뒤 패드 추가'),(905,59,320,'검은 손가락과 주변 배경에 마스크'),(943,23,480,'479·481 대비 타깃 면적 감소, 검은 그리퍼와 인접 패드에 침범'),(943,39,480,'479·481과 달리 손에 든 패드와 트레이 패드 동시 포함'),(943,58,420,'들어 올린 타깃 옆 트레이 패드 침범, 440에서 재발'),(943,59,420,'419·421과 달리 검은 그리퍼 손가락에 마스크'),(943,72,460,'459의 손에 든 타깃 마스크가 크게 줄고 아래 트레이 패드로 번짐')]:
  cases.setdefault((t,ep),[]).append((f,n))
records=[]
for r in eps:
 t,e=int(r['task']),int(r['episode']); w=windows[t,e];s=int(w['one_frame_spike']);notes=cases.get((t,e),[]);details=' / '.join(f'f{s if f=="spike" else f} {n}' for f,n in notes)
 if not details:
  details='선별 장면에서 단정 어려움' if (t,e)==(943,80) else '추가로 확정한 오류 없음 (표본 검토)'
 records.append(dict(task=t,episode=e,source_job=jobs[t,e],frames=r['frames'],status=('전후 또는 원본 확대 확인' if any(isinstance(f,int) for f,_ in notes) else '표본에서 인접 패드 표시 관찰') if notes else '표본 검토',observation=details,spike=s,near_hand=w['hand_proximity_frame'],motion_candidate=r['candidate_frame']))
with (root/'review.csv').open('w',encoding='utf-8-sig') as fp:
 writer=csv.DictWriter(fp,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
parts=['<!doctype html><meta charset=utf-8><title>패드 마스크 검토</title><style>body{font:16px system-ui;margin:2rem;max-width:1250px}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}th{position:sticky;top:0;background:white}a{color:#064da5}small{color:#444}</style><h1>Task 905·943 패드 마스크 검토</h1><p>174개 에피소드, 77,860프레임. 전체 프레임의 마스크를 공간 6픽셀 간격으로 검사하고 에피소드별 시작·마지막·가림·급변 장면을 선별해 영상과 대조했습니다. 표본에서 발견한 오류만 표시했습니다. 완전 가림 구간의 물체 정체는 영상만으로 단정하기 어렵습니다.</p><p><a href="review-examples.jpg">원본 해상도 비교</a> · <a href="review.csv">에피소드별 판독표 CSV</a> · <a href="http://localhost:8780/">검토 UI</a></p><table><tr><th>Task</th><th>에피소드</th><th>육안 관찰</th><th>비교 이미지</th><th>뷰어 프레임</th></tr>']
for r in sorted(records,key=lambda x:(x['task'],x['episode'])):
 t,e,s,h=r['task'],r['episode'],r['spike'],r['near_hand']; tag=f'{t}-{e:03}'; seq=f'sequence-{tag}.jpg'
 links=f'<a href="{tag}.jpg">원본/마스크</a> · <a href="context-{tag}.jpg">순간 변화/가림 전후</a>'
 if (root/seq).exists():links+=f' · <a href="{seq}">시계열</a>'
 extra=[f for f,_ in cases.get((t,e),[]) if isinstance(f,int)]
 ff=list(dict.fromkeys([s,int(h)]+extra));direct=' · '.join(f'<a href="http://localhost:8780/task000{t}_head/frame.png?episode={e}&amp;frame={f}&amp;overlay=1">{f}</a>' for f in ff)
 parts.append(f'<tr><td>{t}</td><td>{e}</td><td>{html.escape(r["observation"])}</td><td>{links}</td><td>{direct}</td></tr>')
parts.append('</table>');(root/'index.html').write_text('\n'.join(parts))
print(collections.Counter(r['task'] for r in records if r['status']!='표본 검토'))
