"""Render a silent archived-results walkthrough; requires Pillow and ffmpeg."""
from pathlib import Path
import argparse,json,subprocess,textwrap
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(ROOT/'output/submission/cs419_colpali/demo.mp4'));a=ap.parse_args()
 out=Path(a.out).resolve();out.parent.mkdir(parents=True,exist_ok=True)
 frames=ROOT/'tmp/pdfs/demo_frames';frames.mkdir(parents=True,exist_ok=True)
 data=ROOT/'docs/results'
 m=json.loads((data/'evaluation_manifest.json').read_text())
 rankings={n:json.loads((data/f'rankings_{n}_paper_energy.json').read_text()) for n in ['bm25','bm25_chunk','colpali']}
 def example(qid):
  gold=next(k for k,v in m['qrels'][qid].items() if v>0)
  q=next(q for q in m['queries'] if q['query_id']==qid)
  ranks={n:next(i+1 for i,x in enumerate(rs[qid]) if x['page_id']==gold) for n,rs in rankings.items()}
  return q,gold,ranks
 q,gold,ranks=example('pe038');q2,gold2,ranks2=example('pe050')
 metrics=json.loads((data/'metrics_all_tasks.json').read_text())
 cards=[('ColPali retrieval demo',[
 'Stack Overflow | CS419 seminar',
 'Silent walkthrough of saved experimental outputs.',
 'This is an archived-results replay, not live model inference.',
 'Follow two Energy queries over the same 977 candidate pages.']),
 ('1. Load the saved experiment',[
 'Inputs: evaluation_manifest.json and the three paper_energy ranking files.',
 'Systems: Tesseract OCR + whole-page BM25, chunked BM25, ColPali v1.3.',
 'Each query ranks all 977 pages. One source page is labelled relevant.',
 'The ranks shown next are read directly from the saved JSON files.']),
 ('2. Select a difficult query',[
 f"pe038: {q['query']}",
 f'Labelled page: {gold}',
 'The page contains a sideways table. OCR text is garbled.',
 'Next: inspect the saved ColPali top-five ranking.']),
 ('3. Inspect the saved top five',[
 'pe038 | ColPali | page ID and raw similarity score',
 *[f"{i+1}. {x['page_id']}   score {x['score']:.3f}" for i,x in enumerate(rankings['colpali']['pe038'][:5])],
 'The labelled page is absent from these five results.']),
 ('4. Find the labelled page',[
 'pe038 | gold-page ranks out of 977 candidates',
 *[f'{n}: rank {v}' for n,v in ranks.items()],
 'All ranks exceed 5: nDCG@5 = 0 and Recall@5 = 0 for every system.',
 'ColPali ranks it closer, but this is still a retrieval failure.']),
 ('5. Contrast with another query',[
 f"pe050: {q2['query']}",
 *[f'{n}: gold-page rank {v}' for n,v in ranks2.items()],
 'ColPali puts the labelled page first; both BM25 variants miss the top five.',
 'A single successful example does not establish a general advantage.']),
 ('6. Check all four tasks',[
 '400 queries | four separate candidate pools | nDCG@5 on a 0-100 scale',
 *[f"{n}: macro nDCG@5 = {metrics['macro'][n]['ndcg@5']*100:.1f}" for n in rankings],
 'Paired gain over whole-page BM25: +7.8 points, 95% interval [5.2, 10.4].',
 'AI alone: no clear difference. Larger index and slower ColPali queries.']),
 ('7. Verify and reproduce',[
 'python src/evaluate_retrieval.py --task energy --check-reference --check-only',
 'Validates saved rankings and metric conventions; does not run the model.',
 'For fresh OCR/model inference, follow src/README.md and the Kaggle notebooks.',
 'Source: pinned ViDoRe Energy dataset; archived team rankings and metadata.',
 'Full code and evidence are included in the submission source folder.'])]
 fontpath='/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf'
 if not Path(fontpath).exists():fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
 title=ImageFont.truetype(fontpath,40);body=ImageFont.truetype(fontpath,25);small=ImageFont.truetype(fontpath,20)
 durations=[9,13,13,16,15,15,16,13]
 for idx,(heading,lines) in enumerate(cards):
  im=Image.new('RGB',(1280,720),'#101c2c');d=ImageDraw.Draw(im)
  d.rectangle((0,0,1280,8),fill='#3cd9b3');d.text((55,45),heading,font=title,fill='white');y=135
  for line in lines:
   wrapped=textwrap.wrap(line,width=83,break_long_words=False)
   for linepart in wrapped:
    d.text((55,y),linepart,font=body,fill='#e0e8f2');y+=36
   y+=18
  assert y<663,(heading,y)
  d.text((55,675),'ARCHIVED RESULTS | No audio | No live model execution',font=small,fill='#93aecb')
  d.text((1160,675),f'{idx+1}/{len(cards)}',font=small,fill='#3cd9b3')
  im.save(frames/f'card_{idx:02}.png')
 playlist=frames/'playlist.txt'
 playlist.write_text(''.join(f"file '{frames/f'card_{i:02}.png'}'\nduration {sec}\n" for i,sec in enumerate(durations))+f"file '{frames/f'card_{len(cards)-1:02}.png'}'\n")
 subprocess.run(['ffmpeg','-y','-hide_banner','-loglevel','error','-f','concat','-safe','0','-i',str(playlist),'-r','24','-c:v','libopenh264','-b:v','1600k','-pix_fmt','yuv420p','-movflags','+faststart','-an',str(out)],check=True)
 print(out)
if __name__=='__main__':main()
