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
const statusNames = {completed_with_warnings:'Completed with warnings', squeeze_incomplete:'Squeeze incomplete', in_progress:'In progress', completed:'Completed', converged:'Converged',
  polishing_incomplete:'Polishing incomplete', failed:'Failed', interrupted:'Interrupted', stalled:'Stalled',
  checks_need_attention:'Checks need attention', needs_attention:'Needs attention', pending:'Pending',
  planned:'After correction', passed:'Cooling target met', not_met:'Cooling target not met',
  invalid:'Invalid check', incomplete:'Incomplete scan', complete:'Completed', not_run:'Not run'};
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
    if (tag==='svg') {element.setAttribute('viewBox','0 0 360 80');element.setAttribute('role','img');element.setAttribute('aria-label',`${spec.name} ${spec.target?'relative to target':`in ${spec.unit}`}`);}
    card.append(element);
  }
  $('metric-grid').append(card);
}
const metricTarget = (spec, targets, plane) => targets[Array.isArray(spec.target)?spec.target[plane]:spec.target];
function chartMetric(spec, rows, targets) {
  const chart=$(spec.key+'-chart'); chart.replaceChildren();
  const series=[0,1].map(plane=>rows.map((row,i)=>{
    const v=spec.get(row.metrics)[plane];
    if(!spec.target)return finite(v)?[i,v]:null;
    const target=spec.key==='cminus' ? (row.metrics.c_minus_tol || targets.c_minus) : metricTarget(spec,targets,plane);
    return finite(v)&&finite(target)&&target>0 ? [i,Math.abs(v)/target] : null;
  }));
  const values=series.flat().filter(Boolean).map(p=>p[1]);
  if (!values.length) {svg(chart,'text',{x:8,y:44},'No recorded measurements');return;}
  const max=spec.target?Math.max(1.2,...values):Math.max(1e-12,...values)*1.1;
  const x=i=>8+i/Math.max(1,rows.length-1)*344, y=v=>67-v/max*55;
  if(spec.target)svg(chart,'line',{x1:8,x2:352,y1:y(1),y2:y(1),stroke:'#b2bfc8','stroke-dasharray':'4 4'});
  svg(chart,'text',{x:8,y:10},spec.target?'1 = target':`Full scale: ${fmt(max)} ${spec.unit}`);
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
  let detail=data.phase==='Final polishing'?'Final polishing at nominal settings.'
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
  const padding=(ymax-ymin)*.08;ymin-=padding;ymax+=padding;
  const x=v=>60+(v-xmin)/(xmax-xmin)*360, y=v=>145-(v-ymin)/(ymax-ymin)*120;
  const label=v=>Math.abs(v)>=.01&&Math.abs(v)<1000?v.toFixed(3).replace(/\.?0+$/,''):fmt(v);
  for(let i=0;i<=2;i++){
    const v=ymin+(ymax-ymin)*i/2;
    svg(chart,'line',{x1:60,x2:420,y1:y(v),y2:y(v),stroke:'#e2e9ef'});
    svg(chart,'text',{x:55,y:y(v)+4,'text-anchor':'end'},label(v));
  }
  svg(chart,'text',{x:60,y:160},label(xmin));
  svg(chart,'text',{x:420,y:160,'text-anchor':'end'},label(xmax));
  svg(chart,'text',{x:240,y:177,'text-anchor':'middle'},xLabel);
  svg(chart,'text',{x:60,y:14},yLabel);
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
  $('checks-output').textContent=data.checks_output?`Saved results: ${data.checks_output}`:'';
}
const ipStages = [
  {key:'waist', title:'IP waist', chart:'ip-waist-chart', value:'ip-waist-objective'},
  {key:'chromatic_dy_and_coupling', title:'Chromatic Dy and coupling correction', chart:'ip-coupling-chart', value:'ip-coupling-objective'},
  {key:'coupling_dispersion', title:'On-momentum coupling / dispersion', chart:'ip-coupling-chart', value:'ip-coupling-objective'},
  {key:'chromatic_coupling_dispersion', title:'Off-momentum improvement', chart:'ip-chromatic-chart', value:'ip-chromatic-objective'}
];
const ipMetrics = [
  {key:'max_ip_alpha', limitKey:'waist_alpha_tolerance', name:'Max |α|', unit:'—', format:v=>v.toFixed(5)},
  {key:'max_ip_beta_relative_error', limitKey:'waist_beta_relative_tolerance', name:'Max |Δβ / β|', unit:'%', format:v=>(100*v).toFixed(3)},
  {key:'max_ip_f1001', limitKey:'ip_rdt_tolerance', name:'Max |f₁₀₀₁|', unit:'—', format:fmt},
  {key:'max_ip_f1010', limitKey:'ip_rdt_tolerance', name:'Max |f₁₀₁₀|', unit:'—', format:fmt},
  {key:'max_ip_dy_m', limitKey:'ip_dy_tolerance', name:'Max |Dy|', unit:'µm', format:v=>(1e6*v).toFixed(3)},
  {key:'c_minus', limitKey:'c_minus_tolerance', name:'Global |C−|', unit:'—', format:fmt}
];
const ipStateNames = {pending:'Waiting', planned:'Waiting', cached:'Response ready',
  calibrating:'Measuring response', correcting:'Correcting', completed:'Finished', failed:'Failed'};
const ipStopNames = {targets_met:'Physical targets met', targets_met_after_cached_restart:'Physical targets met after cached restart', small_improvement:'Improvement below stopping threshold',
  iteration_limit:'Iteration limit reached', solver_failed:'Cached-model solver did not converge', stalled:'No improving step found', model_converged:'Model converged', on_momentum_targets_unmet:'Skipped: on-momentum targets unmet'};
function ipNode(parent, tag, text, className='') {
  const node=document.createElement(tag);node.textContent=text;node.className=className;parent.append(node);return node;
}
function ipTargetRows(stageKey, baseline, metrics, settings) {
  const keys=stageKey==='waist'?['max_ip_alpha','max_ip_beta_relative_error']:
    ['c_minus','max_ip_f1001','max_ip_f1010','max_ip_dy_m','max_ip_alpha','max_ip_beta_relative_error'];
  return keys.map(key=>{
    const spec=ipMetrics.find(item=>item.key===key), value=metrics?.[key], before=baseline?.[key], limit=settings?.[spec.limitKey];
    return {spec,value,before,limit,passed:finite(value)&&finite(limit)?value<=limit*(1+1e-7):null,
      change:finite(before)&&before>0&&finite(value)?100*(value/before-1):null};
  });
}
function belowWarning(issues, observable, value, delta=0) {
  const issue=issues?.find(i=>i.observable===observable && i.delta===delta);
  return finite(issue?.warning_limit) && value<=issue.warning_limit;
}
function renderIPTargets(parent, stageKey, baseline, metrics, settings, issues) {
  const rows=ipTargetRows(stageKey,baseline,metrics,settings);
  const known=rows.filter(row=>row.passed!==null), passed=known.filter(row=>row.passed).length;
  if(!known.length&&!rows.some(row=>finite(row.limit)||finite(row.before)))return;
  ipNode(parent,'p',known.length?`${passed}/${known.length} physical limits met`:'Physical limits · waiting for the first trial','ip-target-summary');
  const wrap=ipNode(parent,'div','','table-wrap ip-target-wrap');
  const table=ipNode(wrap,'table','','ip-target-table');
  const headings=ipNode(ipNode(table,'thead',''),'tr','');
  for(const label of ['Quantity','Start → current','Limit','Status'])ipNode(headings,'th',label);
  const body=ipNode(table,'tbody','');
  for(const row of rows){
    const {spec,value,before,limit,passed,change}=row;
    const tr=ipNode(body,'tr','');
    const label=ipNode(tr,'th',`${spec.name}${spec.unit==='—'?'':` [${spec.unit}]`}`);label.scope='row';
    const values=ipNode(tr,'td',`${finite(before)?spec.format(before):'—'} → `);
    const minor=belowWarning(issues,spec.key,value);
    const current=ipNode(values,'span',finite(value)?spec.format(value):'—',passed===null||minor?'':passed?'ip-value-pass':'ip-value-fail');
    current.title=passed===null?'No recorded limit':passed?'Within limit':'Above limit';
    if(finite(change))ipNode(values,'small',Math.abs(change)<.05?'Unchanged':`${Math.abs(change).toFixed(1)}% ${change<0?'lower':'higher'}`,Math.abs(change)<.05?'hint':change<0?'improved':'increased');
    ipNode(tr,'td',finite(limit)?`≤ ${spec.format(limit)}`:'Not recorded');
    const state=ipNode(tr,'td','');
    ipNode(state,'span',passed===null?'—':passed?'Met':'Above',passed===null||minor?'':`ip-target-state ${passed?'met':'above'}`);
  }
}
function ipObjectiveChart(id, history) {
  const chart=$(id);chart.replaceChildren();
  const rows=(history||[]).filter(row=>finite(row.objective));
  if(!rows.length){svg(chart,'text',{x:60,y:90},'Waiting for correction trials');return;}
  const log=rows.every(row=>row.objective>0);
  const transform=v=>log?Math.log10(v):v;
  const values=rows.map(row=>transform(row.objective));
  let low=Math.min(...values), high=Math.max(...values);
  const pad=Math.max((high-low)*.1, log?.08:Math.max(Math.abs(high)*.02,1e-6));low-=pad;high+=pad;
  const x=i=>62+(rows.length===1?0:i/(rows.length-1))*354;
  const y=v=>142-(transform(v)-low)/(high-low)*116;
  svg(chart,'text',{x:62,y:14},`Weighted objective${log?' · log scale':''}`);
  for(let i=0;i<=4;i++){
    const position=low+(high-low)*i/4, value=log?10**position:position;
    const yy=142-i*116/4;
    svg(chart,'line',{x1:62,x2:416,y1:yy,y2:yy,stroke:'#e2e9ef'});
    const label=Math.abs(value)>=.01&&Math.abs(value)<1e4?Number(value.toPrecision(3)).toString():fmt(value);
    svg(chart,'text',{x:55,y:yy+4,'text-anchor':'end'},label);
  }
  const ticks=rows.length<=7?rows.map((_,i)=>i):Array.from(new Set(Array.from({length:6},(_,i)=>Math.round(i*(rows.length-1)/5))));
  for(const i of ticks){
    svg(chart,'line',{x1:x(i),x2:x(i),y1:26,y2:142,stroke:'#edf1f4'});
    svg(chart,'text',{x:x(i),y:158,'text-anchor':'middle'},String((rows[i].iteration??i)+1));
  }
  svg(chart,'text',{x:240,y:177,'text-anchor':'middle'},'Correction trial');
  svg(chart,'path',{d:rows.map((row,i)=>`${i&&row.fit_method===rows[i-1].fit_method?'L':'M'}${x(i)},${y(row.objective)}`).join(' '),fill:'none',stroke:'#087d6c','stroke-width':2});
  rows.forEach((row,i)=>{
    const rejected=row.accepted===false;
    const dot=svg(chart,'circle',{cx:x(i),cy:y(row.objective),r:3.5,fill:rejected?'white':'#087d6c',stroke:rejected?'#b57a15':'#087d6c','stroke-width':1.8});
    svg(dot,'title',{},`Trial ${(row.iteration??i)+1}: ${row.objective.toPrecision(6)} · ${row.fit_method==='cached_restart'?'cached restart':'standard fit'}${rejected?' · rejected':row.accepted===true?' · accepted':''}`);
  });
}
let ipDisplayedRun=null;
function acceptedOptionalIPStage(key, stage) {
  return key==='chromatic_coupling_dispersion' && stage.status==='completed'
    && stage.target_met===true && !(stage.acceptance_failures||[]).length
    && ['stalled','solver_failed','iteration_limit','small_improvement'].includes(stage.stop_reason);
}
function renderIP(data) {
  $('ip-panel').hidden=!data.ip_status;
  if(!data.ip_status)return;
  if(ipDisplayedRun!==data.run_id){$('ip-response-details').open=false;ipDisplayedRun=data.run_id;}
  const ipMiss=data.ip_result?.targets_met===false&&data.ip_status==='completed';
  const ipWarning=ipMiss&&(data.ip_result.warnings?.length??1)>0;
  badge('ip-status',ipWarning?'Completed with warnings':ipMiss?'Completed with target misses':data.ip_status==='completed'?'Accepted':data.ip_status==='incomplete'?'Targets not met':statusNames[data.ip_status]||data.ip_status.replaceAll('_',' '),ipWarning?'warn':ipMiss?'':data.ip_status==='completed'?'good':['failed','incomplete'].includes(data.ip_status)?'bad':'');
  const stages=data.ip_stages||{}, result=data.ip_result, context=data.ip_context||{};
  const ipSettings=context.settings||{};
  const joint='chromatic_dy_and_coupling' in stages;
  $('ip-coupling-chart').closest('article').querySelector('h4').textContent=joint?'Chromatic Dy and coupling convergence':'Coupling / dispersion convergence';
  const activeStages=ipStages.filter(spec=>spec.key in stages);
  const finished=activeStages.filter(spec=>['completed','incomplete'].includes(stages[spec.key]?.status)).length;
  $('ip-chromatic-chart').closest('article').hidden=!('chromatic_coupling_dispersion' in stages);
  const skipped=activeStages.filter(spec=>['on_momentum_targets_unmet','waist_targets_unmet'].includes(stages[spec.key]?.stop_reason)).length;
  const passedStages=activeStages.filter(spec=>stages[spec.key]?.status==='completed').length;
  const stopped=finished-passedStages-skipped;
  $('ip-summary').textContent=`${passedStages}/${activeStages.length} stages passed${stopped?` · ${stopped} stopped short`:''}${skipped?` · ${skipped} skipped`:''}${finite(result?.elapsed_s)?` · ${duration(result.elapsed_s)}`:''}. ${joint?'One skew fit covers the synchronous and off-momentum optics.':'On-momentum restoration precedes off-momentum improvement.'}`;
  const container=$('ip-stages');container.replaceChildren();
  const responses=$('ip-responses');responses.replaceChildren();
  for(const [index,spec] of activeStages.entries()){
    const stage=stages[spec.key]||{status:'pending'}, history=stage.history||[];
    const acceptedOptional=acceptedOptionalIPStage(spec.key,stage);
    const wasSkipped=['on_momentum_targets_unmet','waist_targets_unmet'].includes(stage.stop_reason);
    const done=stage.status==='completed', active=['correcting','calibrating'].includes(stage.status);
    const issues=result?.issues?.filter(i=>i.stage===spec.key)??stage.issues;
    const stageWarning=(issues??[]).some(i=>!finite(i.warning_limit)||i.value>i.warning_limit);
    const article=ipNode(container,'article','',`ip-stage${done?' done':active?' active':''}`);
    const heading=ipNode(article,'div','','ip-stage-heading');
    ipNode(heading,'span',String(index+1),'ip-stage-number');ipNode(heading,'h4',spec.title);
    ipNode(heading,'span',acceptedOptional?'Accepted':wasSkipped?'Skipped':stage.status==='incomplete'?'Targets not met':ipStateNames[stage.status]||stage.status.replaceAll('_',' '),`badge ${done?'good':stage.status==='failed'?'bad':stage.status==='incomplete'&&(!issues?.length||stageWarning)?'warn':''}`);
    const source=stage.response_source==='nominal cache'?'Cached nominal response':stage.response_source==='measured on seed'?'Response measured on this machine':'Response pending';
    ipNode(article,'p',source);
    if(stage.fit_method==='cached_restart'){
      const recovery=stage.recovery;
      ipNode(article,'small',recovery
        ? recovery.retained?'Cached restart accepted · independent reload passed':'Cached restart rejected · previous candidate retained'
        :'Cached restart in progress · preservation limits fixed at stage entrance');
    }
    if(stage.status==='calibrating'&&stage.total){
      const bar=document.createElement('progress');bar.max=stage.total;bar.value=stage.completed||0;bar.setAttribute('aria-label',`${spec.title} response columns`);article.append(bar);
      ipNode(article,'small',`${stage.completed||0} / ${stage.total} columns measured`);
    }else{
      const accepted=stage.accepted_steps??history.filter(row=>row.accepted===true).length;
      const unknown=history.length>0&&history.every(row=>row.accepted===undefined||row.accepted===null);
      ipNode(article,'small',wasSkipped?'Not attempted':history.length?`${unknown?history.length:accepted} ${unknown?'recorded trials':'accepted steps'}${!unknown?` · ${history.length} trials`:''}`:done?'Stage finished':stage.status==='cached'?'Ready for validation':'Waiting for measurements');
    }
    if(acceptedOptional)ipNode(article,'small',stage.accepted_steps===0?'Accepted — no further improvement':'Accepted — improvement retained');
    else if(stage.stop_reason)ipNode(article,'small',ipStopNames[stage.stop_reason]||stage.stop_reason.replaceAll('_',' '));
    const stageBaseline=context.stage_before?.[spec.key]||(index===0?context.before||result?.before:stages[activeStages[index-1].key]?.metrics);
    const stageMetrics=stage.metrics||history.at(-1)?.metrics;
    if(spec.key==='chromatic_dy_and_coupling'){
      ipNode(article,'p','Fit BPM resonance driving terms and dispersion together. Verify |C−| on the reloaded lattice.','hint');
      const guard=stage.waist_preservation_limits;
      if(guard)ipNode(article,'small',`Skew preservation limits · β error ≤ ${(100*guard.max_ip_beta_relative_error).toFixed(4)}% · |α| ≤ ${guard.max_ip_alpha.toFixed(5)}`);
      if(stage.acceptance_failures?.length)ipNode(article,'small',stage.acceptance_failures.join(' · '));
    }
    if(spec.key==='chromatic_coupling_dispersion'){
      ipNode(article,'p','Reduce off-momentum Dy and coupling while preserving the on-momentum limits. These off-momentum objectives have no absolute pass threshold.','hint');
      if(finite(ipSettings.off_beta_rms_tolerance))ipNode(article,'small',`Off-momentum β change ≤ ${(100*ipSettings.off_beta_rms_tolerance).toFixed(1)}% RMS; C− ≤ max(${ipSettings.off_coupling_growth} × starting C−, ${fmt(ipSettings.c_minus_tolerance)}).`);
    }
    if(!wasSkipped)renderIPTargets(article,spec.key,stageBaseline,stageMetrics,ipSettings,issues);

    const first=history.find(row=>finite(row.objective))?.objective, last=history.filter(row=>finite(row.objective)).at(-1)?.objective;
    $(spec.value).textContent=finite(last)?stage.fit_method==='cached_restart'?`${fmt(last)} · objective reset at restart`:`${fmt(first)} → ${fmt(last)}`:'';
    ipObjectiveChart(spec.chart,history);
    const detail=ipNode(responses,'div','','ip-response-row');ipNode(detail,'strong',spec.title);
    ipNode(detail,'p',source);
    if(stage.stop_reason)ipNode(detail,'p',`Optimizer stop: ${stage.stop_reason.replaceAll('_',' ')}`);
    if(stage.solver?.message)ipNode(detail,'p',`Solver: ${stage.solver.message}${finite(stage.solver.iterations)?` (${stage.solver.iterations} iterations)`:''}`);
    const check=stage.response_check;
    if(check?.skipped){
      ipNode(detail,'p',check.reason||'Directional probes disabled');
    }else if(check){
      const errors=(check.relative_errors||[]).map(v=>finite(v)?`${(100*v).toFixed(1)}%`:'—').join(', ');
      ipNode(detail,'p',`${check.passed?'Validation passed':'Validation failed'} · direction discrepancies: ${errors}${finite(check.tolerance)?` · limit ${(100*check.tolerance).toFixed(0)}%`:''}`);
    }else ipNode(detail,'p','Directional validation has not been recorded.');
  }
  const before=context.before||result?.before, waist=stages.waist?.metrics;
  const current=result?.after||stages.chromatic_dy_and_coupling?.metrics||stages.chromatic_coupling_dispersion?.metrics||stages.coupling_dispersion?.metrics||waist;
  $('ip-current-heading').textContent=result?.status==='completed'?(data.chromatic_optics?'After IP stages':'Final'):'Current';
  $('ip-values-context').textContent=before?'Comparison with the globally corrected input':'Starting values have not been published yet.';
  const body=$('ip-metrics');body.replaceChildren();
  const skewIssues=stages.chromatic_dy_and_coupling?.issues;
  for(const spec of ipMetrics){
    const tr=ipNode(body,'tr',''), name=ipNode(tr,'th',spec.name);name.scope='row';
    if(spec.unit!=='—')ipNode(name,'span',` [${spec.unit}]`,'ip-mobile-unit');
    ipNode(tr,'td',spec.unit,'hint');
    for(const metrics of [before,waist,current]){
      const value=metrics?.[spec.key];
      const td=ipNode(tr,'td',finite(value)?spec.format(value):'—');
      const limit=ipSettings[spec.limitKey];
      if(metrics===current&&finite(value)&&finite(limit)){
        td.className=value<=limit*(1+1e-7)?'ip-value-pass':belowWarning(skewIssues,spec.key,value)?'':'ip-value-fail';
        td.title=`Limit: ${spec.format(limit)}${spec.unit==='—'?'':` ${spec.unit}`}`;
      }
    }
  }
  const off=current?.off_momentum||{};
  $('ip-off-momentum').hidden=!Object.keys(off).length;
  const offBody=$('ip-off-metrics');offBody.replaceChildren();
  const startOff=context.stage_before?.chromatic_dy_and_coupling?.off_momentum;
  $('ip-off-description').textContent=joint
    ? 'Waist → joint fit. Each β error is relative to clean optics. The limit applies to its increase from the waist.'
    : 'Before the off-momentum stage → retained machine. Momentum offsets include the local radiation sawtooth.';
  const headings=offBody.closest('table').querySelectorAll('th');
  headings[4].textContent=joint?'βx error RMS [%]':'βx change RMS [%]';
  headings[5].textContent=joint?'βy error RMS [%]':'βy change RMS [%]';
  headings[6].textContent=joint?'Allowed increase [pp]':'β RMS limit [%]';
  for(const [delta,row] of Object.entries(off).sort((a,b)=>Number(a[0])-Number(b[0]))){
    const tr=ipNode(offBody,'tr','');
    ipNode(tr,'td',(100*Number(delta)).toFixed(2));
    const pair=(before,after,scale=1)=>`${finite(before)?fmt(before*scale):'—'} → ${finite(after)?fmt(after*scale):'—'}`;
    ipNode(tr,'td',pair(row.before_dy_rms_m,row.dy_rms_m,1000));
    ipNode(tr,'td',pair(row.before_c_minus,row.c_minus));
    const cLimit=finite(ipSettings.c_minus_tolerance)&&finite(ipSettings.off_coupling_growth)&&finite(row.before_c_minus)?Math.max(ipSettings.c_minus_tolerance,ipSettings.off_coupling_growth*row.before_c_minus):null;
    ipNode(tr,'td',finite(cLimit)?`≤ ${fmt(cLimit)}`:'—');
    for(const key of ['betx','bety']){
      const value=joint?pair(startOff?.[delta]?.beta_error_rms?.[key],row.beta_error_rms?.[key],100):
        finite(row.beta_change_rms?.[key])?(100*row.beta_change_rms[key]).toFixed(3):'—';
      ipNode(tr,'td',value);
    }
    ipNode(tr,'td',finite(ipSettings.off_beta_rms_tolerance)?`≤ ${(100*ipSettings.off_beta_rms_tolerance).toFixed(1)}`:'—');
  }
  const rdtBox=$('ip-rdt-values');rdtBox.replaceChildren();
  if(joint && current?.bpm_rdt_rms){
    const limits=context.joint_fit?.bpm_rdt_limits||[];
    const table=ipNode(rdtBox,'table',''), head=ipNode(ipNode(table,'thead',''),'tr','');
    for(const h of ['Δδ [%]','BPM |f₁₀₀₁| RMS','Limit','BPM |f₁₀₁₀| RMS','Limit'])ipNode(head,'th',h);
    const body=ipNode(table,'tbody','');
    for(const [delta,row] of Object.entries({...off,'0':current}).sort((a,b)=>Number(a[0])-Number(b[0]))){
      const bounds=limits.find(r=>r[0]===Math.abs(Number(delta)));
      const tr=ipNode(body,'tr','');
      ipNode(tr,'td',(100*Number(delta)).toFixed(2));
      for(const [i,k] of ['f1001','f1010'].entries()){
        const v=row.bpm_rdt_rms?.[k], limit=bounds?.[i+1];
        const minor=belowWarning(skewIssues,`bpm_${k}_rms`,v,Number(delta));
        ipNode(tr,'td',fmt(v),finite(v)&&finite(limit)&&!minor?(v<=limit*(1+1e-7)?'ip-value-pass':'ip-value-fail'):'');
        ipNode(tr,'td',finite(limit)?fmt(limit):'—');
      }
    }
  }
  $('ip-result').textContent=result?(ipMiss?`Targets missed. Continuing with the verified machine at ${result.output}`:result.status==='completed'?`Accepted machine: ${result.output}`:
    result.status==='incomplete'?`Acceptance not met: ${(result.acceptance_failures||[]).join('; ')||'A stage stopped before meeting its targets'}. Candidate saved for inspection; global-corrected input retained.`:
    `IP correction failed: ${result.error}. Global-corrected input retained.`):finished===activeStages.length?'Stages finished; saving and checking acceptance.':data.ip_status==='planned'?'IP correction will follow the global correction.':'Live values update as correction trials finish.';

}

function renderChromaticOptics(data) {
  const state=data.chromatic_optics;
  $('normal-panel').hidden=!state;
  if(!state)return;
  const done=state.status==='completed', retained=state.status==='retained';
  const names={planned:'Waiting',preparing:'Preparing',cached:'Cache ready',preparing_response:'Preparing response',
    correcting:'Correcting',restoring:'Restoring IPs',validating:'Validating',completed:'Accepted',retained:'Input retained',not_run:'Skipped',failed:'Failed'};
  badge('normal-status',names[state.status]||state.status,done||retained?'good':state.status==='failed'?'bad':'');
  $('normal-summary').textContent=`${state.message||'Scheduled after IP correction'} · ${state.accepted_steps||0} accepted steps${finite(state.elapsed_s)?` · ${duration(state.elapsed_s)}`:''}`;
  const current=retained?state.before:state.after|| (state.metrics?{...state.metrics,...(state.status==='restoring'?state.restoration_metrics:{})}:null);
  const cost=retained?state.initial_objective:state.objective;
  $('normal-objective').textContent=finite(cost)?`Objective: ${fmt(state.initial_objective)} → ${fmt(cost)}`:'';
  const points=(state.history||[]).slice();
  if((done||retained)&&finite(cost))points.push({iteration:points.length,objective:cost,accepted:done});
  if(finite(state.initial_objective))points.unshift({iteration:-1,objective:state.initial_objective});
  ipObjectiveChart('normal-chart',points);
  const limits=$('normal-limits');limits.replaceChildren();
  renderIPTargets(limits,'coupling_dispersion',state.before,current,state.ip_limits||{},state.issues);
  const tbody=$('normal-metrics');tbody.replaceChildren();
  const cfg=state.limits||{};
  const before=state.before?.off_momentum||{}, after=current?.off_momentum||{};
  const pair=(a,b,k=1)=>`${fmt(finite(a)?a*k:null)} → ${fmt(finite(b)?b*k:null)}`;
  for(const delta of Object.keys(after).sort((a,b)=>Number(a)-Number(b))){
    const a=before[delta]||{},b=after[delta],tr=ipNode(tbody,'tr','');
    ipNode(tr,'td',(100*Number(delta)).toFixed(2));
    for(const p of ['x','y'])ipNode(tr,'td',pair(a.phase_error_rms?.[p],b.phase_error_rms?.[p]));
    ipNode(tr,'td',pair(a.dx_error_rms_m,b.dx_error_rms_m));
    for(const i of [0,1])ipNode(tr,'td',pair(a.tune_errors?.[i],b.tune_errors?.[i]));
    const guarded=(start,value,limit,scale=1)=>{
      const td=ipNode(tr,'td',`${fmt(finite(start)?start*scale:null)} → `);
      const known=finite(value)&&finite(limit);
      const span=ipNode(td,'span',fmt(finite(value)?value*scale:null),known?(value<=limit?'ip-value-pass':'ip-value-fail'):'');
      span.title=finite(limit)?`Limit: ${fmt(limit*scale)}`:'Limit unavailable';
    };
    guarded(a.c_minus,b.c_minus,Math.max(state.ip_limits?.c_minus_tolerance,cfg.off_coupling_growth*a.c_minus));
    guarded(a.dy_rms_m,b.dy_rms_m,Math.max(cfg.off_dy_floor_m,cfg.off_dy_growth*a.dy_rms_m),1000);
    for(const p of ['betx','bety'])guarded(a.beta_error_rms?.[p],b.beta_error_rms?.[p],Math.max(cfg.off_beta_error_floor,cfg.off_beta_error_growth*a.beta_error_rms?.[p]),100);
  }
  $('normal-guards').textContent=finite(cfg.off_coupling_growth)?`Off-momentum guards: C− ≤ max(${fmt(state.ip_limits?.c_minus_tolerance)}, ${cfg.off_coupling_growth} × input); Dy RMS ≤ max(${1000*cfg.off_dy_floor_m} mm, ${cfg.off_dy_growth} × input); β error RMS ≤ max(${100*cfg.off_beta_error_floor}%, ${cfg.off_beta_error_growth} × input). On-momentum changes are also checked.`:'';
  $('normal-diagnostics').textContent=[state.stop_reason?.replaceAll('_',' '),state.solver?.message,
    finite(state.solver?.iterations)?`${state.solver.iterations} matrix-solver iterations`:'',
    ...(state.acceptance_failures||[]),state.error,
    state.validation?`${state.validation.filter(v=>v.status==='ok').length}/${state.validation.length} validation momenta stable`:'',
    state.cache?`Response: ${state.cache}`:'',state.output?`Retained machine: ${state.output}`:''].filter(Boolean).join(' · ');
}

function render(data) {
  renderIP(data);
  renderChromaticOptics(data);
  latest=data;
  $('empty').hidden=data.available; $('dashboard').hidden=!data.available;
  if(!data.available){$('empty-detail').textContent=data.path;return;}
  const mode=data.metadata.workflow, terminal=!['waiting','in_progress'].includes(data.status);
  const now=Date.now()/1000, age=now-(data.updated||now);
  renderActivity(data,age);
  renderChecks(data);
  badge('status',statusNames[data.status]||data.status, ['completed','converged'].includes(data.status)?'good':data.status==='failed'?'bad':terminal?'warn':'');
  $('phase').textContent=data.phase;
  $('stage').textContent=data.stage|| (terminal?'Correction sequence ended':'Waiting for the next progress event');
  $('elapsed').textContent=duration((terminal?data.updated:now)-data.started);
  $('freshness').textContent=`Last record ${duration(age)} ago`;
  const notices=[];
  const quality=data.quality;
  const issues=quality?.issues??[], warnings=quality?.warnings??issues;
  $('quality-issues').hidden=!quality?.tracking_ready||!issues.length;
  if(!$('quality-issues').hidden){
    $('quality-summary').textContent=`Correction history · ${issues.length} missed target${issues.length===1?'':'s'} · ${warnings.length} warning${warnings.length===1?'':'s'}`;
    $('quality-list').replaceChildren();
    for(const issue of issues){
      const name=issue.stage.replaceAll('_',' ');
      const offset=finite(issue.delta)?` at ${(100*issue.delta).toFixed(1)}%`:'';
      const level=finite(issue.warning_limit)?`, warning above ${issue.warning_limit}`:'';
      const warning=!finite(issue.warning_limit)||issue.value>issue.warning_limit;
      const detail=issue.observable
        ?`${name} · ${issue.observable}${offset} = ${issue.value.toPrecision(6)} (target ${issue.limit}${level}).`
        :`${name} · ${issue.message}.`;
      ipNode($('quality-list'),'li',(warning?'Warning · ':'')+detail);
    }
  }
  const finalWarnings=quality?.final_warnings??warnings;
  if(quality?.tracking_ready&&finalWarnings.length)notices.push(`Final machine has ${finalWarnings.length} correction warning${finalWarnings.length===1?'':'s'}.`);
  if(quality?.error)notices.push(quality.error);
  if(data.status==='polishing_incomplete'||data.correction_status==='polishing_incomplete')notices.push('The final machine setting was reached, but final polishing did not satisfy every target.');
  if(data.checks_status==='needs_attention')notices.push('Post-correction checks need attention. Inspect each result; the saved corrected machine is retained.');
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
