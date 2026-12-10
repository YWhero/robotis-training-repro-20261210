from propose import *
body=['<!doctype html><html lang="ko"><meta charset="utf-8"><title>타깃 패드 수정 프레임</title><style>body{font:16px system-ui;max-width:850px;margin:auto;padding:24px}img{display:block;width:min(100%,780px);background:#101010}section{margin:24px 0}</style><h1>타깃 패드 수정 프레임</h1><p>각 행은 왼쪽부터 원본 영상, 수정 전 마스크, 수정 후 마스크입니다. 프레임 번호를 누르면 8780 뷰어의 수정본이 열립니다.</p>']
for (t,e),fs in sorted(select.items()):
 for f in fs:
  n=f'{t}-{e:03}-{f:04}';url=f'http://localhost:8780/task000{t}_head/frame.png?episode={e}&amp;frame={f}&amp;overlay=1'
  body.append(f'<section>Task {t} · 에피소드 {e} · <a href="{url}">프레임 {f}</a><img loading="lazy" src="{n}.jpg" alt="원본 영상, 수정 전, 수정 후"></section>')
(out/'index.html').write_text('\n'.join(body))
