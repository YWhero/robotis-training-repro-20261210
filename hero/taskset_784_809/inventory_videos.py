"""Reproduce the video-length audit or decode representative selected-source frames."""
import argparse
import concurrent.futures
import json
from pathlib import Path
from torchcodec.decoders import VideoDecoder
from common import DATA,write


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,default=DATA);p.add_argument('--decode-only',action='store_true')
    args=p.parse_args();root=args.dataset.resolve();jobs=[];decoded=[]
    for split in ['train','validation']:
        info=json.loads((root/split/'meta/info.json').read_text());seen=set()
        for line in (root/split/'meta/episodes.jsonl').read_text().splitlines():
            episode=json.loads(line);index=episode['episode_index'];task=episode['source_task']
            representative=task not in seen;seen.add(task)
            for key,feature in info['features'].items():
                if feature.get('dtype')!='video':continue
                path=root/split/info['video_path'].format(episode_chunk=index//info['chunks_size'],episode_index=index,video_key=key)
                if args.decode_only and not representative:continue
                jobs.append((split,index,task,episode['length'],key.rsplit('.',1)[-1],path,representative))
    def probe(job):
        split,index,task,expected,camera,path,representative=job
        decoder=VideoDecoder(str(path),device='cpu',dimension_order='NHWC',num_ffmpeg_threads=1)
        result={'split':split,'episode':index,'task':task,'expected':expected,'camera':camera,'frames':len(decoder),
            'fps':decoder.metadata.average_fps,'begin':decoder.metadata.begin_stream_seconds,'end':decoder.metadata.end_stream_seconds}
        if representative:
            frame=decoder.get_frames_at(indices=[0,len(decoder)-1]);result['decoded_shape']=list(frame.data.shape)
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(probe,jobs))
    if not args.decode_only:write(root/'full_video_frame_inventory.json',results)
    write(root/'decode_validation.json',[r for r in results if 'decoded_shape' in r])
    print(json.dumps({'streams_checked':len(results),'shorter_than_parquet':sum(r['frames']<r['expected'] for r in results),'decoded_streams':sum('decoded_shape' in r for r in results)}))


if __name__=='__main__':main()
