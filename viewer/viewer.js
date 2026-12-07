'use strict';
const $ = id => document.getElementById(id);
const ns = 'http://www.w3.org/2000/svg';
let latest = null, busy = false, controller = null;
const finite = value => typeof value === 'number' && Number.isFinite(value);
const fmt = value => finite(value) ? (value === 0 ? '0' : value.toExponential(2)) : '—';
const duration = seconds => {
  if (!finite(seconds)) return '—';
  seconds = Math.max(0, Math.floor(seconds));
  return seconds >= 3600 ? `${Math.floor(seconds/3600)}h ${Math.floor(seconds%3600/60)}m`
    : seconds >= 60 ? `${Math.floor(seconds/60)}m ${seconds%60}s` : `${seconds}s`;
};
const statusNames = {in_progress:'In progress', completed:'Completed', converged:'Converged',
  polishing_incomplete:'Polishing incomplete', failed:'Failed', interrupted:'Interrupted', stalled:'Stalled'};
function svg(parent, type, attrs = {}, text) {
  const element = document.createElementNS(ns, type);
  for (const [name, value] of Object.entries(attrs)) element.setAttribute(name, value);
  if (text !== undefined) element.textContent = text;
  parent.appendChild(element); return element;
}
function badge(id, text, tone='') { $(id).textContent=text; $(id).className=`badge ${tone}`; }
function position(value, mode) {
  return finite(value) ? mode === 'error_ramp' ? `${(100*value).toFixed(3)}%` : `${value.toFixed(4)} × nominal β*` : '—';
}
const metricSpecs = [
  {key:'cminus',name:'Coupling |C−|',unit:'',target:'c_minus',get:m=>[m?.coupling?.c_minus].map(v=>finite(v)?Math.abs(v):null)},
  {key:'phase',name:'Phase RMS · x / y',unit:'turns',target:'phase_rms',get:m=>m?.phase_optics?.phase_rms || []},
  {key:'dy',name:'Vertical dispersion RMS',unit:'m',target:'dy_rms',get:m=>[m?.coupling?.dy_rms]},
  {key:'dx',name:'Horizontal dispersion RMS',unit:'m',target:'dx_rms',get:m=>[m?.phase_optics?.dx_rms]},
  {key:'tunes',name:'Tune error · x / y',unit:'',target:'tune',get:m=>m?.phase_optics?.tune_error || []},
  {key:'chroma',name:'Chromaticity error · x / y',unit:'',target:'chromaticity',get:m=>m?.chromaticity?.chromaticity_error || []}
];
for (const spec of metricSpecs) {
  const card = document.createElement('article'); card.className='panel metric';
  const head=document.createElement('header'), title=document.createElement('b'), unit=document.createElement('span');
  title.textContent=spec.name; unit.textContent=spec.unit; head.append(title,unit); card.append(head);
  for (const [tag, suffix, cls] of [['div','value','value'],['small','target',''],['svg','chart','']]) {
    const element=tag==='svg'?document.createElementNS(ns,tag):document.createElement(tag);
    element.id=`${spec.key}-${suffix}`; if(tag!=='svg')element.className=cls;
    if (tag==='svg') {element.setAttribute('viewBox','0 0 360 80');element.setAttribute('role','img');element.setAttribute('aria-label',`${spec.name} relative to target`);}
    card.append(element);
  }
  $('metric-grid').append(card);
}
function chartMetric(spec, rows, targets) {
  const chart=$(spec.key+'-chart'); chart.replaceChildren();
  const series=[0,1].map(plane=>rows.map((row,i)=>{
    const v=spec.get(row.metrics)[plane];
    const target=spec.key==='cminus' ? (row.metrics.c_minus_tol || targets.c_minus) : targets[spec.target];
    return finite(v)&&finite(target)&&target>0 ? [i,Math.abs(v)/target] : null;
  }));
  const values=series.flat().filter(Boolean).map(p=>p[1]);
  if (!values.length) {svg(chart,'text',{x:8,y:44},'No recorded measurements');return;}
  const max=Math.max(1.2,...values), x=i=>8+i/Math.max(1,rows.length-1)*344, y=v=>67-v/max*55;
  svg(chart,'line',{x1:8,x2:352,y1:y(1),y2:y(1),stroke:'#b2bfc8','stroke-dasharray':'4 4'});
  svg(chart,'text',{x:8,y:10},'1 = target');
  for (const [i, points] of series.entries()) {
    let path='', connected=false;
    points.forEach(p=>{if(!p){connected=false;return;}path+=`${connected?'L':'M'}${x(p[0])},${y(p[1])} `;connected=true;});
    svg(chart,'path',{d:path,fill:'none',stroke:i?'#a265b1':'#087d6c','stroke-width':1.7});
    const last=points.at(-1);
    if(last){const circle=svg(chart,'circle',{cx:x(last[0]),cy:y(last[1]),r:3,fill:i?'#a265b1':'#087d6c'});svg(circle,'title',{},`${i?'y':'x'}: ${last[1].toFixed(3)} × target`);}
  }
}
function chartProgress(data) {
  const chart=$('progress-chart'); chart.replaceChildren();
  const width=Math.max(260,chart.clientWidth);chart.setAttribute('viewBox',`0 0 ${width} 190`);
  const mode=data.metadata.workflow, trials=[...data.attempts,...(data.trial?[data.trial]:[])];
  if(!finite(data.initial)||!finite(data.accepted)){svg(chart,'text',{x:20,y:90},'Waiting for the initial machine setting');return;}
  const maxIndex=Math.max(1,...trials.map(t=>t.index)), ymin=mode==='error_ramp'?0:1;
  const ymax=mode==='error_ramp'?1:Math.max(1.1,data.initial);
  const x=i=>50+i/maxIndex*(width-65), y=v=>155-(v-ymin)/(ymax-ymin)*135;
  for(let i=0;i<=4;i++){
    const v=ymin+(ymax-ymin)*i/4;
    svg(chart,'line',{x1:50,x2:width-15,y1:y(v),y2:y(v),stroke:'#e6edf1'});
    svg(chart,'text',{x:40,y:y(v)+4,'text-anchor':'end'},mode==='error_ramp'?`${(v*100).toFixed(0)}%`:v.toFixed(2));
  }
  let held=data.initial, path=`M${x(0)},${y(held)} `;
  trials.forEach(t=>{
    const to=t.to_fraction??t.to_factor;
    if(t.status==='accepted')held=to;
    path+=`L${x(t.index)},${y(held)} `;
  });
  svg(chart,'path',{d:path,fill:'none',stroke:'#087d6c','stroke-width':2.5});
  trials.forEach(t=>{
    const to=t.to_fraction??t.to_factor;
    if(!finite(to))return;
    const color=t.status==='accepted'?'#087d6c':t.status==='rejected'?'#bb4051':'#b57a15';
    const point=svg(chart,'circle',{cx:x(t.index),cy:y(to),r:4,fill:t.status==='accepted'?color:'#fff',stroke:color,'stroke-width':2});
    svg(point,'title',{},`Attempt ${t.index}: ${position(to,mode)} · ${t.status.replace('_',' ')}`);
  });
  for(const i of [...new Set([0,Math.round(maxIndex/2),maxIndex])])svg(chart,'text',{x:x(i),y:181,'text-anchor':'middle'},String(i));
}
function renderActivity(data, age) {
  const operations={coupling:'Correcting coupling and vertical dispersion',
    optics:'Correcting phase advances and horizontal dispersion',
    chromaticity:'Correcting chromaticity Q′',
    'Preparing responses / SVDs':'Computing response matrices and SVDs',
    'Initial orbit cleanup':'Cleaning the initial orbit and selecting its weight',
    'Preparing orbit for correction':'Cleaning the orbit and finding periodic optics',
    'Finding stable optics':'Finding stable optics; scanning tunes if needed'};
  const terminal=!['waiting','in_progress'].includes(data.status);
  let title=operations[data.stage]||data.stage||data.phase;
  let detail=data.phase==='Final polishing'?'Final polishing at nominal settings.'
    : data.trial?`Attempt ${data.trial.index}: ${position(data.trial.from_fraction??data.trial.from_factor,data.metadata.workflow)} → ${position(data.trial.to_fraction??data.trial.to_factor,data.metadata.workflow)}`
    : 'Initial machine preparation and correction.';
  let tone='';
  if(terminal){
    title=['completed','converged'].includes(data.status)?'Run completed':statusNames[data.status]||data.status;
    detail=data.status==='polishing_incomplete'?'Nominal beta was reached. Final polishing stopped before all goals passed.':'The correction sequence has ended.';
    tone=['completed','converged'].includes(data.status)?'finished':'warning';
  }else if(data.process_present===false){
    title='Simulation process ended';detail='No final result was recorded. Check the simulation terminal.';tone='warning';
  }else if(age>30){
    detail+=` Last update ${duration(age)} ago; the last reported operation may still be running.`;
  }
  $('activity').className=`activity ${tone}`;
  // Avoid repeating screen-reader announcements when only the clock changes.
  if($('activity-title').textContent!==title)$('activity-title').textContent=title;
  $('activity-detail').textContent=detail;
}
function render(data) {
  latest=data;
  $('empty').hidden=data.available; $('dashboard').hidden=!data.available;
  if(!data.available){$('empty-detail').textContent=data.path;return;}
  const mode=data.metadata.workflow, terminal=!['waiting','in_progress'].includes(data.status);
  const now=Date.now()/1000, age=now-(data.updated||now);
  renderActivity(data,age);
  badge('status',statusNames[data.status]||data.status, ['completed','converged'].includes(data.status)?'good':terminal?'warn':'');
  $('phase').textContent=data.phase;
  $('stage').textContent=data.stage|| (terminal?'Correction sequence ended':'Waiting for the next progress event');
  $('elapsed').textContent=duration((terminal?data.updated:now)-data.started);
  $('freshness').textContent=`Last record ${duration(age)} ago`;
  const notices=[];
  if(data.status==='polishing_incomplete')notices.push('The final machine setting was reached, but final polishing did not satisfy every target.');
  if(!terminal&&data.process_present===false)notices.push('The simulation process has exited without a final result in this feed.');
  else if(!terminal&&age>30)notices.push('No recent progress. This may be a long calculation or a stopped IPython run; the feed alone cannot distinguish them.');
  if(data.invalid_lines)notices.push(`${data.invalid_lines} malformed or unsupported records skipped.`);
  $('notice').hidden=!notices.length; $('notice').textContent=notices.join(' ');
  $('accepted-label').textContent=mode==='error_ramp'?'Accepted error strength':'Accepted beta scale';
  $('accepted').textContent=position(data.accepted,mode);
  $('proposed').textContent=position(data.trial?.to_fraction??data.trial?.to_factor,mode);
  $('step-size').textContent=data.trial?`Attempt ${data.trial.index} · ${duration(now-data.trial.started)} elapsed`:'No trial in progress';
  $('steps').textContent=`${data.accepted_count} accepted`; $('rejections').textContent=`${data.rejected_count} rejected`;
  $('iterations').textContent=data.iteration_count;
  const noise=data.metadata.noise||{};
  $('noise').textContent=Object.values(noise).some(v=>v>0)?`Readout noise enabled`:'Readout noise off';
  $('noise').title=`Orbit: ${fmt(noise.orbit)} m; RDT: ${fmt(noise.coupling)}; phase: ${fmt(noise.phase)} turns`;
  $('progress-title').textContent=mode==='error_ramp'?'Error and nonlinear-strength ramp':'Beta squeeze';
  chartProgress(data);
  const rows=data.iterations.slice(-Number($('window').value)), targets=data.metadata.targets||{};
  $('metric-context').textContent=data.metrics ? `Latest readout · ${data.metrics_attempt?`attempt ${data.metrics_attempt}`:data.phase.toLowerCase()} · green x / purple y`:'No measurements yet';
  for(const spec of metricSpecs){
    const values=spec.get(data.metrics), target=spec.key==='cminus'?(data.c_minus_tol||targets.c_minus):targets[spec.target];
    const available=values.length&&values.every(finite), good=available&&values.every(v=>Math.abs(v)<target);
    const element=$(spec.key+'-value'); element.textContent=available?values.map(fmt).join(' / '):'—';element.className=`value ${available?(good?'good':'bad'):''}`;
    $(spec.key+'-target').textContent=`Target < ${fmt(target)}${spec.key==='chroma'&&!available?' · not measured':''}`;
    chartMetric(spec,rows,targets);
  }
  for(const [id,key,title] of [['orbit-ready','orbit_ready','Orbit bounds'],['all-ready','all_targets_met','Enabled goals'],['chroma-ready','chromaticity_target_met',"Q′ goal"]]){
    const value=data.metrics?.[key]; $(id).textContent=`${title}: ${value===true?'pass':value===false?'not met':'not measured'}`;
    $(id).className=value===true?'ready':value===false?'not-ready':'';
  }
  const stages=data.stage_results||{}, detail=stages[$('trial-stage').value];
  $('trial-details').hidden=!Object.keys(stages).length;
  $('trial-status').textContent=detail?`${statusNames[detail.status]||detail.status}${detail.stop_reason?' · '+detail.stop_reason.replaceAll('_',' '):''}`:'No result for this stage yet';
  $('gain-trials').replaceChildren();
  for(const trial of detail?.gain_trials||[]){
    const delta=finite(trial.after?.objective)&&finite(trial.objective_before)?trial.objective_before-trial.after.objective:null;
    let decision=trial.accepted?'Accepted':trial.error||'Rejected: objective did not decrease';
    if(!trial.accepted&&!trial.error&&delta>0)decision='Rejected: improvement below noise margin';
    const row=document.createElement('tr');
    [trial.gain,fmt(delta),fmt(trial.noise_margin),decision].forEach((value,i)=>{
      const cell=document.createElement('td');cell.textContent=value;if(i===3)cell.className=trial.accepted?'accepted':'rejected';row.append(cell);
    });$('gain-trials').append(row);
  }
  const tbody=$('attempts');tbody.replaceChildren();
  const attempts=[...data.attempts,...(data.trial?[data.trial]:[])].reverse();
  attempts.forEach(t=>{
    const row=document.createElement('tr');
    [t.index,position(t.from_fraction??t.from_factor,mode),position(t.to_fraction??t.to_factor,mode),t.status.replace('_',' '),duration(t.seconds)].forEach((value,index)=>{
      const cell=document.createElement('td');cell.textContent=value;if(index===3)cell.className=t.status;row.append(cell);
    });tbody.append(row);
  });
  const log=$('log'), atBottom=log.scrollHeight-log.scrollTop-log.clientHeight<40;
  log.textContent=data.logs.map(row=>`${new Date(row.time*1000).toLocaleTimeString()} ${row.logger}: ${row.message}`).join('\n');
  if(atBottom)log.scrollTop=log.scrollHeight;
  $('source').textContent=`${data.path} · input: ${data.metadata.input||'—'} · run ${data.run_id?.slice(0,8)||'—'}`;
}
async function poll(){
  if(busy||$('freeze').checked||!$('run').value)return;
  busy=true;controller=new AbortController();const run=$('run').value;
  const timeout=setTimeout(()=>controller.abort(),5000);
  try{
    const response=await fetch(`/api/progress?run=${encodeURIComponent(run)}`,{signal:controller.signal,cache:'no-store'});
    if(!response.ok)throw new Error(`HTTP ${response.status}`);
    const data=await response.json();
    if(run!==$('run').value)return;
    badge('connection','Viewer connected','good');render(data);
  }catch(error){if(run===$('run').value&&!$('freeze').checked)badge('connection','Viewer disconnected','bad');}
  finally{clearTimeout(timeout);busy=false;}
}
async function init(){
  try{
    const response=await fetch('/api/runs');if(!response.ok)throw new Error('Unable to list runs');
    const runs=await response.json();
    for(const run of runs){const option=document.createElement('option');option.value=run.id;option.textContent=({error_ramp:'Error ramp · 101b',squeeze:'Beta squeeze · 101',custom:'Custom run'})[run.id]||run.id.replaceAll('_',' ');$('run').append(option);}
    const preferred=new URLSearchParams(location.search).get('run')||localStorage.getItem('fccee-viewer-run');
    if(runs.some(r=>r.id===preferred))$('run').value=preferred;
    poll();setInterval(poll,1000);
  }catch(error){badge('connection','Viewer unavailable','bad');$('empty-detail').textContent='Could not connect. Reload the page after starting progress_viewer.py.';}
}
$('run').addEventListener('change',()=>{localStorage.setItem('fccee-viewer-run',$('run').value);controller?.abort();latest=null;$('dashboard').hidden=true;$('empty').hidden=false;});
$('trial-stage').addEventListener('change',()=>{if(latest)render(latest);});
window.addEventListener('resize',()=>{if(latest)chartProgress(latest);});
$('window').addEventListener('change',()=>{if(latest)render(latest);});
$('freeze').addEventListener('change',()=>{if($('freeze').checked){controller?.abort();badge('connection','Display frozen','warn');}else poll();});
init();
