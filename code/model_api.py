"""Classify one building's local images through a selected vision-model API."""
from __future__ import annotations
import argparse,base64,csv,hashlib,io,json,os,re
from pathlib import Path
from urllib.parse import quote
import requests
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
SYSTEM='You are a precise building recovery assessment assistant. Always respond with valid JSON only, no markdown, no thinking text.'
LABELS={'empty_lot','rebuilt_equal','rebuilt_improved','rebuilt_degraded','obscured'}
PROVIDERS={
    'claude':('ANTHROPIC_API_KEY','https://api.anthropic.com/v1'),
    'gpt':('OPENAI_API_KEY','https://api.openai.com/v1'),
    'gemini':('GEMINI_API_KEY','https://generativelanguage.googleapis.com/v1beta'),
    'glm':('ZAI_API_KEY','https://api.z.ai/api/paas/v4'),
    'qwen':('QWEN_API_KEY','http://127.0.0.1:8088/v1'),
}

def build_prompt(rows):
    image_list='\n'.join(f"Image {i}: {'PRE-FIRE ' if r['phase']=='pre' else 'POST-FIRE'} ({r['capture_date']})" for i,r in enumerate(rows,1))
    return f'''You are looking at multiple Google Street View images of the same building location, in chronological order:

{image_list}

Compare the most recent PRE-FIRE image with the most recent POST-FIRE image and classify the recovery trajectory into ONE category:
- empty_lot: structure is gone, lot cleared, no rebuilding visible
- rebuilt_equal: new building of similar size and quality to the original
- rebuilt_improved: new building clearly larger, taller, or higher quality
- rebuilt_degraded: new building clearly smaller or lower quality
- uncertain: cannot determine

CRITICAL RULES:
1. If EVERY image (both pre AND post) shows mostly trees, vegetation, or forest with NO clear building visible → return "uncertain". Do NOT guess "empty_lot" when the building is hidden by canopy.
2. If the building cannot be clearly identified in either pre or post images → return "uncertain".
3. Use intermediate-date images as supporting evidence (debris clearance, foundations, framing).

Respond with ONLY valid JSON, no other text:
{{"trajectory":"<class>","confidence":<0.0-1.0>,"evidence":"<one sentence comparing latest pre and latest post>","debris_present":<true/false>,"notes":"<brief observation or empty string>"}}'''

def encode_image(path):
    with Image.open(path) as image:
        image=image.convert('RGB')
        if max(image.size)>768:image.thumbnail((768,768),Image.Resampling.LANCZOS)
        stream=io.BytesIO();image.save(stream,format='JPEG',quality=85)
    return base64.b64encode(stream.getvalue()).decode('ascii')

def load_sequence(manifest,building,image_root,verify_hashes=False):
    with Path(manifest).open(encoding='utf-8-sig',newline='') as stream:
        rows=[r for r in csv.DictReader(stream) if r['crash_id']==str(building)]
    rows.sort(key=lambda r:int(r['image_index']))
    if not 2<=len(rows)<=8:raise ValueError('The selected building must have two to eight images')
    if {r['phase'] for r in rows}!={'pre','post'}:raise ValueError('Both pre-fire and post-fire images are required')
    if [r['capture_date'] for r in rows]!=sorted(r['capture_date'] for r in rows):raise ValueError('Image dates must be chronological')
    root=Path(image_root).resolve();images=[]
    for r in rows:
        path=(root/r['image_file']).resolve()
        if not path.is_relative_to(root):raise ValueError('Image paths must stay within image-root')
        if not path.is_file():raise FileNotFoundError('Missing local image: '+r['image_file'])
        if verify_hashes and hashlib.sha256(path.read_bytes()).hexdigest()!=r['image_sha256']:
            raise ValueError('Image hash differs from archived file: '+r['image_file'])
        images.append(encode_image(path))
    return rows,images

def request_spec(provider,model,prompt,images,api_key,base_url=None,max_tokens=None):
    if provider not in PROVIDERS:raise ValueError('Unknown provider')
    url=(base_url or PROVIDERS[provider][1]).rstrip('/')
    headers={'Content-Type':'application/json'}
    budget=max_tokens or (16000 if provider in ['gpt','gemini'] else 8192 if provider=='glm' else 1024)
    if provider=='claude':
        headers.update({'x-api-key':api_key,'anthropic-version':'2023-06-01'})
        content=[{'type':'image','source':{'type':'base64','media_type':'image/jpeg','data':b}} for b in images]+[{'type':'text','text':prompt}]
        body={'model':model,'max_tokens':budget,'system':SYSTEM,'messages':[{'role':'user','content':content}]}
        return url+'/messages',headers,body
    if provider=='gemini':
        headers['x-goog-api-key']=api_key
        parts=[{'inlineData':{'mimeType':'image/jpeg','data':b}} for b in images]+[{'text':prompt}]
        body={'systemInstruction':{'parts':[{'text':SYSTEM}]},'contents':[{'role':'user','parts':parts}],'generationConfig':{'maxOutputTokens':budget}}
        return url+'/models/'+quote(model,safe='-._')+':generateContent',headers,body
    if api_key:headers['Authorization']='Bearer '+api_key
    content=[{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+b}} for b in images]+[{'type':'text','text':prompt}]
    body={'model':model,'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':content}]}
    body['max_completion_tokens' if provider=='gpt' else 'max_tokens']=budget
    if provider=='qwen':body.update({'temperature':0,'chat_template_kwargs':{'enable_thinking':False}})
    return url+'/chat/completions',headers,body

def parse_result(provider,response):
    if provider=='claude':text='\n'.join(b['text'] for b in response.get('content',[]) if b.get('type')=='text')
    elif provider=='gemini':text='\n'.join(p.get('text','') for p in response['candidates'][0]['content']['parts'] if not p.get('thought'))
    else:
        text=response['choices'][0]['message'].get('content') or ''
        if isinstance(text,list):text='\n'.join(b.get('text','') for b in text if b.get('type')=='text')
    # Some models surround the JSON with a code fence or reasoning text.
    decoder=json.JSONDecoder();result=None
    for match in re.finditer(r'\{',text):
        try:item,_=decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:continue
        if isinstance(item,dict) and 'trajectory' in item:result=item;break
    if result is None:raise ValueError('No trajectory JSON found in the model response')
    label=str(result['trajectory']).strip().lower()
    if label=='uncertain':label='obscured'
    confidence=float(result['confidence'])
    if label not in LABELS or not 0<=confidence<=1:raise ValueError('Invalid category or confidence in the model response')
    evidence=str(result.get('evidence','')).strip()
    if not evidence:raise ValueError('The model response has no visual rationale')
    return {**result,'trajectory':label,'confidence':confidence,'evidence':evidence}

def classify(provider,model,rows,images,api_key,base_url=None,max_tokens=None,http=requests):
    url,headers,body=request_spec(provider,model,build_prompt(rows),images,api_key,base_url,max_tokens)
    response=http.post(url,headers=headers,json=body,timeout=300)
    response.raise_for_status();raw=response.json()
    return parse_result(provider,raw),raw

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider',required=True,choices=PROVIDERS)
    parser.add_argument('--model',required=True,help='Exact model ID available to your account or local server')
    parser.add_argument('--building',required=True)
    parser.add_argument('--manifest',type=Path,default=ROOT/'data/streetview/model_input_images.csv')
    parser.add_argument('--image-root',type=Path,required=True)
    parser.add_argument('--base-url',help='Override the selected provider API base URL')
    parser.add_argument('--max-output-tokens',type=int)
    parser.add_argument('--verify-image-hashes',action='store_true')
    parser.add_argument('--output',type=Path,help='Local JSON destination; default local_data/model_runs/<provider>/<building>.json')
    args=parser.parse_args()
    key=os.environ.get(PROVIDERS[args.provider][0],'')
    if not key and args.provider!='qwen':parser.error('Set '+PROVIDERS[args.provider][0]+' before requesting inference')
    rows,images=load_sequence(args.manifest,args.building,args.image_root,args.verify_image_hashes)
    result,raw=classify(args.provider,args.model,rows,images,key,args.base_url,args.max_output_tokens)
    destination=args.output or ROOT/'local_data/model_runs'/args.provider/(args.building+'.json')
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps({'crash_id':args.building,'provider':args.provider,'model':args.model,'prediction':result,'raw_response':raw},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved local prediction: '+str(destination))

if __name__=='__main__':main()
