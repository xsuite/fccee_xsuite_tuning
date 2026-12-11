'use strict';
const $ = id => document.getElementById(id);
const ns = 'http://www.w3.org/2000/svg';
let latest = null, busy = false, controller = null;
let selectedFolder = '';
const sourceQuery = () => new URLSearchParams(selectedFolder ? {folder:selectedFolder} : {run:$('run').value}).toString();
const finite = value => typeof value === 'number' && Number.isFinite(value);
const fmt = value => finite(value) ? (value === 0 ? '0' : value.toExponential(2)) : '—';
const duration = seconds => {
  if (!finite(seconds)) return '—';
  seconds = Math.max(0, Math.floor(seconds));
  return seconds >= 3600 ? `${Math.floor(seconds/3600)}h ${Math.floor(seconds%3600/60)}m`
    : seconds >= 60 ? `${Math.floor(seconds/60)}m ${seconds%60}s` : `${seconds}s`;
};
const statusNames = {in_progress:'In progress', completed:'Completed', converged:'Converged',
  polishing_incomplete:'Polishing incomplete', failed:'Failed', interrupted:'Interrupted', stalled:'Stalled',
  checks_need_attention:'Checks need attention', needs_attention:'Needs attention', pending:'Pending',
  off_momentum_needs_attention:'Off-momentum correction needs attention', skipped:'Skipped', not_improved:'Input retained',
  planned:'After correction', passed:'Cooling target met', not_met:'Cooling target not met',
  invalid:'Invalid check', incomplete:'Incomplete scan', complete:'Completed', not_run:'Not run'};
function svg(parent, type, attrs = {}, text) {
  const element = document.createElementNS(ns, type);
  for (const [name, value] of Object.entries(attrs)) element.setAttribute(name, value);
  if (text !== undefined) element.textContent = text;
  parent.appendChild(element); return element;
}
function badge(id, text, tone='') { $(id).textContent=text; $(id).className=`badge ${tone}`; }
function axisTicks(min, max, count, integer=false) {
  const raw=(max-min)/Math.max(1,count-1), power=10**Math.floor(Math.log10(raw));
  const factor=[1,2,2.5,5,10].reduce((best,value)=>Math.abs(value-raw/power)<Math.abs(best-raw/power)?value:best);
  const step=integer?Math.max(1,Math.ceil(factor*power)):factor*power, ticks=[];
  const first=Math.ceil(min/step-1e-10), last=Math.floor(max/step+1e-10);
  for(let i=first;i<=last;i++)ticks.push(Number((i*step).toPrecision(14)));
  return {ticks,step};
}
function tickLabel(value, step) {
  if(value===0)return '0';
  if(Math.abs(value)<.001||Math.abs(value)>=1e5){
    const digits=Math.min(12,Math.max(0,Math.ceil(Math.log10(Math.abs(value)/step))+1));
    return value.toExponential(digits).replace(/\.?0+e/,'e').replace('e+','e');
  }
  const digits=Math.min(12,Math.max(0,Math.ceil(-Math.log10(step))+1));
  return value.toFixed(digits).replace(/(\.\d*?)0+$/,'$1').replace(/\.$/,'');
}
function chartAxes(chart, {xmin,xmax,ymin,ymax,left=60,right=420,top=25,bottom=145,
                          xLabel,yLabel,integerX=false,xCount=7,yCount=6}) {
  const x=v=>left+(v-xmin)/(xmax-xmin)*(right-left);
  const y=v=>bottom-(v-ymin)/(ymax-ymin)*(bottom-top);
  const xt=axisTicks(xmin,xmax,xCount,integerX), yt=axisTicks(ymin,ymax,yCount);
  for(const v of yt.ticks){
    svg(chart,'line',{x1:left,x2:right,y1:y(v),y2:y(v),stroke:'#e2e9ef'});
    svg(chart,'line',{x1:left-4,x2:left,y1:y(v),y2:y(v),stroke:'#9baab6'});
    svg(chart,'text',{x:left-7,y:y(v)+4,'text-anchor':'end',class:'axis-tick-y'},tickLabel(v,yt.step));
  }
  for(const v of xt.ticks){
    svg(chart,'line',{x1:x(v),x2:x(v),y1:top,y2:bottom,stroke:'#edf1f4'});
    svg(chart,'line',{x1:x(v),x2:x(v),y1:bottom,y2:bottom+4,stroke:'#9baab6'});
    svg(chart,'text',{x:x(v),y:bottom+16,'text-anchor':'middle',class:'axis-tick-x'},tickLabel(v,xt.step));
  }
  svg(chart,'line',{x1:left,x2:right,y1:bottom,y2:bottom,stroke:'#9baab6'});
  svg(chart,'line',{x1:left,x2:left,y1:top,y2:bottom,stroke:'#9baab6'});
  svg(chart,'text',{x:(left+right)/2,y:bottom+32,'text-anchor':'middle'},xLabel);
  svg(chart,'text',{x:left,y:top-11},yLabel);
  return {x,y};
}
function position(value, mode) {
  return finite(value) ? mode === 'error_ramp' ? `${(100*value).toFixed(3)}%` : `${value.toFixed(4)} × nominal β*` : '—';
}
const metricSpecs = [
  {key:'orbit',name:'Orbit RMS · x / y',unit:'m',orbitHistory:true,target:'orbit_rms',get:m=>[m?.orbit?.x?.bpm_rms,m?.orbit?.y?.bpm_rms]},
  {key:'kicks',name:'Corrector strength RMS · x / y',unit:'µrad',orbitHistory:true,get:m=>[m?.orbit?.x?.kick_rms,m?.orbit?.y?.kick_rms].map(v=>finite(v)?v*1e6:null)},
  {key:'cminus',name:'Coupling |C−|',unit:'',target:'c_minus',get:m=>[m?.coupling?.c_minus].map(v=>finite(v)?Math.abs(v):null)},
  {key:'phase',name:'Phase RMS · x / y',unit:'turns',target:'phase_rms',get:m=>m?.phase_optics?.phase_rms || []},
  {key:'dispersion',name:'Dispersion RMS error · x / y',unit:'m',target:['dx_rms','dy_rms'],get:m=>[m?.phase_optics?.dx_rms,m?.coupling?.dy_rms]},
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
    if (tag==='svg') {element.setAttribute('viewBox','0 0 360 140');element.setAttribute('role','img');element.setAttribute('aria-label',`${spec.name} ${spec.target?'relative to target':`in ${spec.unit}`}`);}
    card.append(element);
  }
  $('metric-grid').append(card);
}
const metricTarget = (spec, targets, plane) => targets[Array.isArray(spec.target)?spec.target[plane]:spec.target];
function chartMetric(spec, rows, targets) {
  const chart=$(spec.key+'-chart'); chart.replaceChildren();
  const series=[0,1].map(plane=>rows.map((row,i)=>{
    const v=spec.get(row.metrics)[plane];
    if(!spec.target)return finite(v)?[i+1,v]:null;
    const target=spec.key==='cminus' ? (row.metrics.c_minus_tol || targets.c_minus) : metricTarget(spec,targets,plane);
    return finite(v)&&finite(target)&&target>0 ? [i+1,Math.abs(v)/target] : null;
  }));
  const values=series.flat().filter(Boolean).map(p=>p[1]);
  if (!values.length) {svg(chart,'text',{x:8,y:44},'No recorded measurements');return;}
  const max=spec.target?Math.max(1.2,...values):Math.max(1e-12,...values)*1.1;
  const {x,y}=chartAxes(chart,{xmin:1,xmax:Math.max(2,rows.length),ymin:0,ymax:max,
    left:55,right:340,top:23,bottom:100,xCount:6,yCount:5,integerX:true,
    xLabel:'Readout in selected window',yLabel:spec.target?'Error / target (1 = target)':spec.unit});
  if(spec.target)svg(chart,'line',{x1:55,x2:340,y1:y(1),y2:y(1),stroke:'#b2bfc8','stroke-dasharray':'4 4'});
  for (const [i, points] of series.entries()) {
    let path='', connected=false;
    points.forEach(p=>{if(!p){connected=false;return;}path+=`${connected?'L':'M'}${x(p[0])},${y(p[1])} `;connected=true;});
    svg(chart,'path',{d:path,fill:'none',stroke:i?'#a265b1':'#087d6c','stroke-width':1.7});
    const last=points.at(-1);
    if(last){const circle=svg(chart,'circle',{cx:x(last[0]),cy:y(last[1]),r:3,fill:i?'#a265b1':'#087d6c'});svg(circle,'title',{},`${i?'y':'x'}: ${last[1].toFixed(3)} ${spec.target?'× target':spec.unit}`);}
  }
}
function renderActivity(data, age) {
  const operations={coupling:'Correcting coupling and vertical dispersion',
    optics:'Correcting phase advances and horizontal dispersion',
    chromaticity:'Correcting chromaticity Q′',
    'Preparing responses / SVDs':'Computing response matrices and SVDs',
    'Loading responses / SVDs':'Loading saved response matrices and SVDs',
    'Initial orbit cleanup':'Cleaning the initial orbit and selecting its weight',
    'Preparing orbit for correction':'Cleaning the orbit and finding periodic optics',
    'Finding stable optics':'Finding stable optics; scanning tunes if needed'};
  const terminal=!['waiting','in_progress'].includes(data.status);
  let title=operations[data.stage]||data.stage||data.phase;
  let detail=data.off_momentum?.status==='in_progress'?'Improving off-momentum optics with existing trims; each trial checks the on-momentum limits.'
    : data.off_momentum?.status==='planned'&&data.correction_status?'Preparing the off-momentum response.'
    : data.phase==='Final polishing'?'Final polishing at nominal settings.'
    : data.checks_status==='in_progress'?'Post-correction analysis; the saved corrected machine is retained.'
    : data.checks_status==='planned'&&data.correction_status?'Saving the retained machine before analysis.'
    : data.trial?`Attempt ${data.trial.index}: ${position(data.trial.from_fraction??data.trial.from_factor,data.metadata.workflow)} → ${position(data.trial.to_fraction??data.trial.to_factor,data.metadata.workflow)}`
    : 'Initial machine preparation and correction.';
  let tone='';
  if(terminal){
    title=['completed','converged'].includes(data.status)?'Run completed':statusNames[data.status]||data.status;
    detail=data.checks_status&&data.checks_status!=='planned'
      ?`Correction: ${statusNames[data.correction_status]||data.correction_status||'—'}. Checks: ${statusNames[data.checks_status]||data.checks_status}.`
      :data.status==='polishing_incomplete'?'Nominal beta was reached. Final polishing stopped before all goals passed.':'The correction sequence has ended.';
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

function checkChart(id, rows, xKey, series, xLabel, yLabel, {target=null, percent=false}={}) {
  const chart=$(id); chart.replaceChildren();
  rows=[...rows].sort((a,b)=>a[xKey]-b[xKey]);
  const valid=rows.filter(row=>finite(row[xKey]));
  const ys=valid.flatMap(row=>series.map(key=>row[key]).filter(finite));
  if(!ys.length){svg(chart,'text',{x:16,y:85},'No measurements yet');return;}
  const xs=valid.map(row=>row[xKey]);
  let xmin=Math.min(...xs), xmax=Math.max(...xs), ymin=Math.min(...ys), ymax=Math.max(...ys);
  if(finite(target)){ymin=Math.min(ymin,target);ymax=Math.max(ymax,target);}
  if(percent){ymin=0;ymax=100;}
  if(xmin===xmax)xmax=xmin+1;
  if(ymin===ymax){const pad=Math.max(Math.abs(ymin)*.01,1e-6);ymin-=pad;ymax+=pad;}
  const padding=percent?0:(ymax-ymin)*.08;ymin-=padding;ymax+=padding;
  const {x,y}=chartAxes(chart,{xmin,xmax,ymin,ymax,xLabel,yLabel,
    integerX:xKey==='turn'||xKey==='trial'});
  if(finite(target))svg(chart,'line',{x1:60,x2:420,y1:y(target),y2:y(target),stroke:'#bb4051','stroke-dasharray':'4 4'});
  series.forEach((key,i)=>{
    let path='', connected=false;
    for(const row of valid){
      if(!finite(row[key])){connected=false;continue;}
      path+=`${connected?'L':'M'}${x(row[xKey])},${y(row[key])} `;connected=true;
      const dot=svg(chart,'circle',{cx:x(row[xKey]),cy:y(row[key]),r:2,fill:i?'#a265b1':'#087d6c'});
      svg(dot,'title',{},`${key}: ${row[key]} at ${row[xKey]}`);
    }
    svg(chart,'path',{d:path,fill:'none',stroke:i?'#a265b1':'#087d6c','stroke-width':1.7});
  });
}

function renderChecks(data) {
  const checks=data.checks||{}, cards=$('check-cards'); cards.replaceChildren();
  $('checks-panel').hidden=!data.checks_status;
  if(!data.checks_status)return;
  $('checks-context').textContent=`Correction: ${statusNames[data.correction_status]||data.correction_status||'in progress'}. Results below are independent checks.`;
  badge('checks-status',statusNames[data.checks_status]||data.checks_status,
    data.checks_status==='completed'?'good':['needs_attention','interrupted'].includes(data.checks_status)?'warn':'');
  for(const [key,check] of Object.entries(checks)){
    const card=document.createElement('article');card.className='check-card';
    const title=document.createElement('h4');title.textContent=check.title;card.append(title);
    const state=document.createElement('span');
    state.className=`badge ${check.status==='passed'?'good':['failed','invalid'].includes(check.status)?'bad':['not_met','incomplete','interrupted'].includes(check.status)?'warn':''}`;
    state.textContent=statusNames[check.status]||check.status;card.append(state);
    const bar=document.createElement('progress');bar.max=check.total||1;
    bar.value=Math.min(check.completed||0,bar.max);bar.setAttribute('aria-label',`${check.title} progress`);card.append(bar);
    const count=document.createElement('small');
    count.textContent=check.total?`${check.completed||0} / ${check.total} ${check.unit}`:'Waiting for correction';card.append(count);
    const result=check.result||{}, summary=document.createElement('p');
    summary.textContent=result.message||check.message||'Pending';card.append(summary);
    const detail=document.createElement('small');
    if(key==='emittance_damping'&&finite(result.final_emittance_pm)){
      detail.textContent=`${result.initial_emittance_pm.toFixed(3)} → ${result.final_emittance_pm.toFixed(3)} pm; final ${result.final_average_turns}-turn mean.`;
    }else if(key==='injection_efficiency'&&finite(result.efficiency)){
      detail.textContent=`${result.surviving_particles}/${result.num_particles} particles after ${result.num_turns} turns. No pass threshold set.`;
      detail.textContent+=result.launch_optics_source==='nominal'?' Fixed nominal off-momentum launch.':' Machine-optics launch (legacy).';
    }
    if(finite(result.elapsed_seconds))detail.textContent+=` Elapsed: ${duration(result.elapsed_seconds)}.`;
    card.append(detail);cards.append(card);
  }
  const points=(checks.momentum_scan?.points||[]).map(p=>({...p,delta_percent:100*p.delta}));
  const central=points.find(p=>p.delta===0);
  const tunes=points.map(p=>({...p,
    qx:finite(p.qx)&&finite(central?.qx)?p.qx-Math.floor(central.qx):null,
    qy:finite(p.qy)&&finite(central?.qy)?p.qy-Math.floor(central.qy):null}));
  checkChart('check-tunes',tunes,'delta_percent',['qx','qy'],'Momentum offset [%]','Tune minus on-momentum integer');
  checkChart('check-coupling',points,'delta_percent',['c_minus'],'Momentum offset [%]','C−');
  const cooling=checks.emittance_damping, result=cooling?.result;
  const initial=result?.initial_emittance_pm??cooling?.samples?.[0]?.emittance_pm;
  const target=finite(initial)?initial*(1-(result?.minimum_shrinkage??cooling?.minimum_shrinkage??.15)):null;
  checkChart('check-emittance',cooling?.samples||[],'turn',['emittance_pm'],'Turn','Emittance [pm]',{target});
  const samples=(checks.injection_efficiency?.samples||[]).map(p=>({...p,survival_percent:100*p.efficiency}));
  const current=samples.filter(p=>finite(p.efficiency)&&finite(p.turn)).at(-1);
  $('check-injection-value').textContent=current
    ?`${current.survival_percent.toFixed(1)}% survival${finite(current.surviving_particles)?` · ${current.surviving_particles} particles surviving`:''} · turn ${current.turn}`
    :'No measurements yet';
  checkChart('check-injection',samples,'turn',['survival_percent'],'Turn','Survival [%]',{percent:true});
  $('checks-output').textContent=data.checks_output?`Saved results: ${data.checks_output}`:'';
}
function renderOffMomentum(data) {
  const stage=data.off_momentum;
  $('off-momentum-panel').hidden=!stage;
  if(!stage)return;
  const active=stage.status==='in_progress', history=stage.history||[];
  badge('off-momentum-status',statusNames[stage.status]||stage.status,
    stage.status==='completed'?'good':['failed','interrupted'].includes(stage.status)?'bad':'');
  $('off-momentum-message').textContent=stage.message||'Scheduled after nominal correction';
  const progress=$('off-momentum-progress');
  progress.hidden=!active;
  if(finite(stage.total)&&stage.total>0){progress.max=stage.total;progress.value=stage.completed||0;}
  else progress.removeAttribute('value');
  const accepted=stage.accepted_iterations??history.filter(row=>row.accepted).length;
  const current=stage.retained_objective??stage.initial_objective;
  $('off-momentum-value').textContent=`Objective: ${fmt(stage.initial_objective)} → ${fmt(current)} · ${accepted} accepted steps`;
  const last=history.at(-1), elapsed=stage.elapsed_seconds??((stage.finished||Date.now()/1000)-(stage.started||Date.now()/1000));
  $('off-momentum-detail').textContent=[duration(elapsed),
    stage.off_momentum_objective==='bpm_phase_dispersion_tunes'?'Off-momentum targets: BPM phases, Dx and tunes':'',
    active&&finite(stage.total)?`${stage.completed||0}/${stage.total} ${stage.unit||''}`:'',
    last?`Last trial: ${last.accepted?'accepted':'rejected'} · gain ${last.gain} · objective ${fmt(last.objective)}`:'',
    last&&!last.accepted?(last.error||last.failed_guards?.join(', ')||'Insufficient objective improvement'):'',
    stage.error||'',stage.stop_reason?.replaceAll('_',' ')||''].filter(Boolean).join(' · ');
  const points=[{trial:0,objective:stage.initial_objective},
    ...history.map((row,i)=>({trial:i+1,objective:row.retained_objective}))];
  checkChart('off-momentum-objective',points,'trial',['objective'],'Trial','Objective');
  $('off-momentum-response').textContent=Object.entries(stage.response_modes||{}).map(([d,mode])=>
    `${(Number(d)*100).toFixed(2)}%: ${mode.replaceAll('_',' ')}`).join(' · ')||'Response calibration pending';
  const tbody=$('off-momentum-metrics');tbody.replaceChildren();
  const baseline=stage.baseline||{}, retained=stage.metrics||baseline;
  for(const d of Object.keys(baseline).sort((a,b)=>Number(a)-Number(b))){
    const row=document.createElement('tr'), cell=document.createElement('td');
    cell.textContent=(Number(d)*100).toFixed(2);row.append(cell);
    for(const key of ['phase_error_rms_x','phase_error_rms_y','dispersion_error_rms_x','beta_beating_rms_x','beta_beating_rms_y','c_minus','tune_error_x','tune_error_y']){
      const format=value=>!finite(value)?'—':key.startsWith('beta')?(value*100).toFixed(2):fmt(value);
      const td=document.createElement('td');td.textContent=`${format(baseline[d]?.[key])} → ${format(retained[d]?.[key])}`;row.append(td);
    }
    tbody.append(row);
  }
  for(const plane of ['x','y']){
    const key='tune_error_'+plane;
    const rows=Object.keys(baseline).map(d=>({delta_percent:100*Number(d),
      before:baseline[d]?.[key], retained:retained[d]?.[key]}));
    checkChart('off-momentum-tune-'+plane,rows,'delta_percent',['before','retained'],
      'Momentum offset [%]',`ΔQ${plane} = Q${plane} − Q${plane},clean`,{target:0});
  }
  $('off-momentum-output').textContent=stage.output_dir?`Saved response, baseline machine and summary: ${stage.output_dir}`:'';
}
function render(data) {
  latest=data;
  $('empty').hidden=data.available; $('dashboard').hidden=!data.available;
  if(!data.available){$('empty-detail').textContent=data.path;return;}
  const mode=data.metadata.workflow, terminal=!['waiting','in_progress'].includes(data.status);
  const now=Date.now()/1000, age=now-(data.updated||now);
  renderActivity(data,age);
  renderChecks(data);
  renderOffMomentum(data);
  badge('status',statusNames[data.status]||data.status, ['completed','converged'].includes(data.status)?'good':terminal?'warn':'');
  $('phase').textContent=data.phase;
  $('stage').textContent=data.stage|| (terminal?'Correction sequence ended':'Waiting for the next progress event');
  $('elapsed').textContent=duration((terminal?data.updated:now)-data.started);
  $('freshness').textContent=`Last record ${duration(age)} ago`;
  const notices=[];
  if(data.status==='polishing_incomplete'||data.correction_status==='polishing_incomplete')notices.push('The final machine setting was reached, but final polishing did not satisfy every target.');
  if(data.checks_status==='needs_attention')notices.push('Post-correction checks need attention. Inspect each result; the saved corrected machine is retained.');
  if(data.off_momentum?.status==='failed')notices.push('Off-momentum correction failed; its input machine was retained. See the stage result below.');
  if(!terminal&&data.process_present===false)notices.push('The simulation process has exited without a final result in this feed.');
  else if(!terminal&&age>30)notices.push('No recent progress. This may be a long calculation or a stopped IPython run; the feed alone cannot distinguish them.');
  if(data.invalid_lines)notices.push(`${data.invalid_lines} malformed or unsupported records skipped.`);
  $('notice').hidden=!notices.length; $('notice').textContent=notices.join(' ');
  $('accepted-label').textContent=mode==='error_ramp'?'Accepted error strength':'Accepted beta scale';
  $('accepted').textContent=position(data.accepted,mode);
  const initialCorrection=data.phase==='Initial correction'&&!terminal;
  $('proposed').textContent=position(data.trial?.to_fraction??data.trial?.to_factor??(initialCorrection?data.initial:null),mode);
  $('step-size').textContent=data.trial?`Attempt ${data.trial.index} · ${duration(now-data.trial.started)} elapsed`
    :initialCorrection?'Initial correction':'No trial in progress';
  $('steps').textContent=`${data.accepted_count} accepted`; $('rejections').textContent=`${data.rejected_count} rejected`;
  $('iterations').textContent=data.iteration_count;
  const noise=data.metadata.noise||{};
  $('noise').textContent=Object.values(noise).some(v=>v>0)?`Readout noise enabled`:'Readout noise off';
  $('noise').title=`Orbit: ${fmt(noise.orbit)} m; RDT: ${fmt(noise.coupling)}; phase: ${fmt(noise.phase)} turns`;
  const rows=data.iterations.slice(-Number($('window').value)), targets=data.metadata.targets||{};
  $('metric-context').textContent=data.metrics ? `Latest readout · ${data.metrics_attempt?`attempt ${data.metrics_attempt}`:data.phase.toLowerCase()} · green x / purple y`:'No measurements yet';
  if(data.off_momentum&&data.correction_status)$('metric-context').textContent='End of nominal correction · off-momentum results are shown separately below';
  for(const spec of metricSpecs){
    const history=spec.orbitHistory?(data.orbit_history||[]).slice(-Number($('window').value)):rows;
    const measured=spec.orbitHistory?history.at(-1)?.metrics:data.metrics;
    const values=spec.get(measured);
    const limits=[0,1].map(plane=>spec.key==='cminus'?(data.c_minus_tol||targets.c_minus):metricTarget(spec,targets,plane));
    const available=values.length&&values.every(finite), good=available&&values.every((v,i)=>Math.abs(v)<limits[i]);
    const element=$(spec.key+'-value'); element.textContent=available?values.map(fmt).join(' / '):'—';element.className=`value ${available&&spec.target?(good?'good':'bad'):''}`;
    $(spec.key+'-target').textContent=spec.target
      ?`Target${Array.isArray(spec.target)?' x / y':''} < ${(Array.isArray(spec.target)?limits:[limits[0]]).map(fmt).join(' / ')}${spec.key==='chroma'&&!available?' · not measured':''}`
      :'Smaller kicks preferred';
    chartMetric(spec,history,targets);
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
  if(busy||$('freeze').checked||(!selectedFolder&&!$('run').value))return;
  busy=true;controller=new AbortController();const source=sourceQuery();
  const timeout=setTimeout(()=>controller.abort(),5000);
  try{
    const response=await fetch(`/api/progress?${source}`,{signal:controller.signal,cache:'no-store'});
    if(!response.ok){
      if(response.status===400)throw new Error((await response.json()).error);
      throw new Error(`HTTP ${response.status}`);
    }
    const data=await response.json();
    if(source!==sourceQuery())return;
    $('folder-error').hidden=true;
    badge('connection','Viewer connected','good');render(data);
  }catch(error){if(source===sourceQuery()&&!$('freeze').checked){
    badge('connection','Unable to read progress','bad');
    $('folder-error').textContent=error.message;$('folder-error').hidden=false;
  }}
  finally{clearTimeout(timeout);busy=false;}
}
async function init(){
  try{
    const response=await fetch('/api/runs');if(!response.ok)throw new Error('Unable to list runs');
    const runs=await response.json();
    const custom=document.createElement('option');custom.value='';custom.textContent='Folder below';custom.disabled=true;$('run').append(custom);
    for(const run of runs){const option=document.createElement('option');option.value=run.id;option.textContent=({error_ramp:'Error ramp · 101b',squeeze:'Beta squeeze · 101',custom:'Custom run'})[run.id]||run.id.replaceAll('_',' ');$('run').append(option);}
    const params=new URLSearchParams(location.search);
    selectedFolder=params.get('folder')||'';
    const preferred=params.get('run')||localStorage.getItem('fccee-viewer-run');
    $('run').value=runs.some(r=>r.id===preferred)?preferred:runs[0].id;
    if(selectedFolder){$('folder').value=selectedFolder;$('run').value='';}
    poll();setInterval(poll,1000);
  }catch(error){badge('connection','Viewer unavailable','bad');$('empty-detail').textContent='Could not connect. Reload the page after starting progress_viewer.py.';}
}
function changeSource(){
  controller?.abort();latest=null;$('freeze').checked=false;
  $('dashboard').hidden=true;$('empty').hidden=false;$('empty-detail').textContent='Connecting…';
  $('folder-error').hidden=true;history.replaceState(null,'',`?${sourceQuery()}`);poll();
}
$('folder-form').addEventListener('submit',event=>{
  event.preventDefault();const folder=$('folder').value.trim();if(!folder)return;
  selectedFolder=folder;$('run').value='';changeSource();
});
$('run').addEventListener('change',()=>{
  selectedFolder='';$('folder').value='';localStorage.setItem('fccee-viewer-run',$('run').value);changeSource();
});
$('trial-stage').addEventListener('change',()=>{if(latest)render(latest);});
$('window').addEventListener('change',()=>{if(latest)render(latest);});
$('freeze').addEventListener('change',()=>{if($('freeze').checked){controller?.abort();badge('connection','Display frozen','warn');}else poll();});
init();
