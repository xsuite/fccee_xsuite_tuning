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
  pending:'Pending', planned:'Planned', incomplete:'Incomplete', complete:'Completed', not_run:'Not run'};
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
const ipStopNames = {targets_met:'Physical targets met', small_improvement:'Small improvement', no_improving_trial:'No improving trial',
  iteration_limit:'Iteration limit reached', solver_failed:'Cached-model solver did not converge', stalled:'No improving step found', model_converged:'Model converged'};
function ipNode(parent, tag, text, className='') {
  const node=document.createElement(tag);node.textContent=text;node.className=className;parent.append(node);return node;
}
function belowWarning(issues, observable, value, delta=0) {
  const issue=issues?.find(i=>i.observable===observable && i.delta===delta);
  return finite(issue?.warning_limit) && value<=issue.warning_limit;
}
function ipObjectiveChart(chart,history) {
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
  svg(chart,'text',{x:240,y:177,'text-anchor':'middle'},'Iteration');
  svg(chart,'path',{d:rows.map((row,i)=>`${i?'L':'M'}${x(i)},${y(row.objective)}`).join(' '),fill:'none',stroke:'#087d6c','stroke-width':2});
  rows.forEach((row,i)=>{
    const rejected=row.accepted===false, input=row.iteration===-1;
    const dot=svg(chart,'circle',{cx:x(i),cy:y(row.objective),r:3.5,fill:rejected?'white':input?'#8353a5':'#087d6c',stroke:rejected?'#b57a15':input?'#8353a5':'#087d6c','stroke-width':1.8});
    svg(dot,'title',{},`Iteration ${(row.iteration??i)+1}: ${row.objective.toPrecision(6)}${rejected?' · rejected':row.accepted===true?' · accepted':''}`);
  });
}
const skewKey='chromatic_dy_and_coupling';
const ipStages=[
  {key:'waist',title:'IP waist',goal:'IP α and β errors'},
  {key:skewKey,title:'Chromatic skew',goal:'Vertical dispersion and coupling'},
  {key:'chromatic_optics',title:'Chromatic optics',goal:'Phase, horizontal dispersion and tunes'}
];
function opticsReading(state){
  return state?.status==='retained'?state.before:state?.after||state?.metrics;
}
function renderStage(spec,stage,index){
  const history=stage.history||[], status=stage.status||'pending';
  const done=status==='completed', retained=status==='retained';
  const active=['preparing','correcting','validating','calibrating','preparing_response'].includes(status);
  const failed=['failed','interrupted'].includes(status);
  const missed=status==='incomplete'||(done&&(stage.target_met===false||stage.targets_met===false));
  const article=ipNode($('ip-stages'),'article','', 'ip-stage');
  if(spec.key==='chromatic_optics')article.id='normal-panel';
  const heading=ipNode(article,'div','','ip-stage-heading');
  const tone=failed?'bad':missed?'warn':done?'good':active?'working':'';
  article.classList.add(tone||'pending');
  ipNode(heading,'span',String(index+1),'ip-stage-number');
  ipNode(heading,'h4',spec.title);
  const names={...ipStateNames,completed:'Completed',retained:'Input retained',not_run:'Skipped',
    validating:'Validating',preparing:'Preparing',preparing_response:'Calibrating'};
  ipNode(heading,'span',missed?'Target miss':names[status]||statusNames[status]||status.replaceAll('_',' '),'badge '+tone);
  ipNode(article,'p',spec.goal,'hint');
  const cost=retained?stage.initial_objective:stage.objective??history.at(-1)?.objective;
  const amount=v=>Number(v.toPrecision(6)).toString();
  const score=ipNode(article,'div','','stage-score');
  if(finite(cost)||finite(stage.initial_objective)){
    ipNode(score,'small','Objective');
    if(finite(stage.initial_objective))ipNode(score,'span',amount(stage.initial_objective)+' → ');
    ipNode(score,'strong',finite(cost)?amount(cost):'…');
  }else if(stage.total){
    const bar=ipNode(score,'progress','');
    bar.value=stage.completed||0;bar.max=stage.total;
    bar.setAttribute('aria-label',spec.title+' response columns');
    ipNode(score,'small',(stage.completed||0)+' / '+stage.total+' columns');
  }else ipNode(score,'small',stage.message||'Waiting for measurements');
  const count=stage.attempts??history.length;
  const accepted=stage.accepted_steps??(history.some(r=>r.accepted!=null)?history.filter(r=>r.accepted).length:null);
  const stop=ipStopNames[stage.stop_reason]||stage.stop_reason?.replaceAll('_',' ');
  const steps=count?(finite(accepted)?accepted+' / '+count+' accepted':count+' iterations'):'';
  ipNode(article,'small',[steps,stop|| (active&&count?'Iteration '+count:'')].filter(Boolean).join(' · '));

  if(history.length||finite(cost)){
    const section=ipNode($('ip-charts'),'article','');
    ipNode(section,'h4',spec.title);
    const plot=svg(section,'svg',{viewBox:'0 0 440 180',role:'img','aria-label':spec.title+' objective per iteration'});
    const points=history.slice();
    if(finite(stage.initial_objective))points.unshift({iteration:-1,objective:stage.initial_objective});
    ipObjectiveChart(plot,points);
  }
  const detail=ipNode($('ip-responses'),'div','','ip-response-row');
  ipNode(detail,'strong',spec.title);
  const solver=stage.solver, guard=stage.waist_preservation_limits;
  ipNode(detail,'p',[stage.response_source,stage.stop_reason,solver?.message,
    finite(solver?.iterations)?solver.iterations+' solver iterations':'',
    finite(stage.elapsed_s)?duration(stage.elapsed_s):'',
    guard?'Waist limits during skew correction · β error ≤ '+(100*guard.max_ip_beta_relative_error).toFixed(4)+'% · |α| ≤ '+guard.max_ip_alpha:''
  ].filter(Boolean).join(' · '));
}

function renderIPTable(data){
  const stages=data.ip_stages||{}, optics=data.chromatic_optics, context=data.ip_context||{};
  const settings=optics?.ip_limits||context.settings||{};
  const skew=stages[skewKey];
  const columns=[
    ['Before IP',context.before||data.ip_result?.before],
    [stages.waist?.status==='correcting'?'Waist so far':'After waist',stages.waist?.metrics],
    [data.ip_result?.after?'After skew':'Skew so far',data.ip_result?.after||skew?.metrics],
    [optics?.status==='retained'?'Input retained':optics?.status==='completed'?'After optics':'Optics so far',opticsReading(optics)]
  ].filter(([,reading])=>reading);
  $('ip-checks').hidden=$('ip-jump').hidden=!columns.length;
  if(!columns.length)return;
  const head=$('ip-columns'),body=$('ip-metrics');
  head.replaceChildren();body.replaceChildren();
  for(const title of ['Quantity',...columns.map(c=>c[0]),'Limit','Status'])ipNode(head,'th',title).scope='col';
  const issues=opticsReading(optics)?optics.issues:skew?.issues;
  const waistOnly=!skew?.metrics&&!data.ip_result?.after&&!opticsReading(optics);
  let known=0,met=0;
  for(const spec of ipMetrics){
    const tr=ipNode(body,'tr','');
    ipNode(tr,'th',spec.name+(spec.unit==='—'?'':' ['+spec.unit+']')).scope='row';
    for(const [i,[,reading]] of columns.entries()){
      const v=reading[spec.key],before=columns[i-1]?.[1][spec.key];
      const cell=ipNode(tr,'td',finite(v)?spec.format(v):'—',i===columns.length-1?'latest-value':'');
      if(finite(v)&&before>0)cell.title=((v/before-1)*100).toFixed(2)+'% from previous stage';
    }
    const limit=settings[spec.limitKey], value=columns.at(-1)[1][spec.key];
    ipNode(tr,'td',finite(limit)?'≤ '+spec.format(limit):'—','limit');
    const status=ipNode(tr,'td','—');
    if(waistOnly&&!['max_ip_alpha','max_ip_beta_relative_error'].includes(spec.key))continue;
    if(!finite(value)||!finite(limit))continue;
    known++;
    const pass=value<=limit*(1+1e-7);
    if(pass)met++;
    status.textContent=pass?'Met':'Above';
    status.className=pass?'ip-value-pass':belowWarning(issues,spec.key,value)?'minor':'ip-value-fail';
  }
  $('ip-limits-summary').hidden=!known;
  badge('ip-limits-summary',met+' / '+known+' within limits',met===known?'good':'warn');
}

let ipDisplayedRun=null;
function renderIP(data){
  const result=data.ip_result, optics=data.chromatic_optics, context=data.ip_context||{};
  $('ip-panel').hidden=$('correction-link').hidden=!data.ip_status&&!optics;
  if($('ip-panel').hidden)return;
  if(ipDisplayedRun!==data.run_id){
    for(const detail of $('ip-panel').querySelectorAll('details'))detail.open=false;
    ipDisplayedRun=data.run_id;
  }
  const stages={...data.ip_stages,chromatic_optics:optics};
  for(const id of ['ip-stages','ip-responses','ip-charts'])$(id).replaceChildren();
  const active=ipStages.filter(spec=>stages[spec.key]);
  active.forEach((spec,i)=>renderStage(spec,stages[spec.key],i));
  $('convergence').hidden=!$('ip-charts').children.length;
  const alerts=[];
  if(result?.targets_met===false)alerts.push('IP correction missed one or more targets.');
  if(result?.status==='incomplete')alerts.push('IP candidate rejected. Global input retained.');
  if(optics?.status==='retained')alerts.push(optics.message||'Chromatic optics input retained.');
  if(optics?.targets_met===false)alerts.push('Chromatic optics missed one or more targets.');
  for(const stage of [result,stages[skewKey],optics]){
    if(stage?.error)alerts.push(stage.error);
    if(stage?.acceptance_failures?.length)alerts.push(...stage.acceptance_failures);
  }
  $('ip-alert').hidden=!alerts.length;
  $('ip-alert').textContent=[...new Set(alerts)].join(' · ');
  $('ip-result').textContent=[result?.output?'IP checkpoint · '+result.output:'',
      finite(result?.elapsed_s)?'IP correction time '+duration(result.elapsed_s):''].filter(Boolean).join(' · ');
  renderIPTable(data);
  const current=result?.after||stages[skewKey]?.metrics;
  $('skew-readings').hidden=!current?.off_momentum&&!current?.bpm_rdt_rms;
  if(!$('skew-readings').hidden)renderSkewReadings(current,context,stages[skewKey]);
  $('normal-readings').hidden=!optics?.before?.off_momentum;
  $('normal-diagnostics').textContent='';
  if(optics)renderChromaticOptics(optics);
}

function renderSkewReadings(current,context,stage){
  const skewIssues=stage?.issues, ipSettings=context.settings||{};
  const off=current?.off_momentum||{};
  $('ip-off-momentum').hidden=!Object.keys(off).length;
  const offBody=$('ip-off-metrics');offBody.replaceChildren();
  const startOff=(stage?.before||context.stage_before?.[skewKey])?.off_momentum;
  for(const [delta,row] of Object.entries(off).sort((a,b)=>Number(a[0])-Number(b[0]))){
    const tr=ipNode(offBody,'tr','');
    ipNode(tr,'td',(100*Number(delta)).toFixed(2));
    const pair=(before,after,scale=1)=>`${finite(before)?fmt(before*scale):'—'} → ${finite(after)?fmt(after*scale):'—'}`;
    ipNode(tr,'td',pair(row.before_dy_rms_m,row.dy_rms_m,1000));
    ipNode(tr,'td',pair(row.before_c_minus,row.c_minus));
    const cLimit=finite(ipSettings.c_minus_tolerance)&&finite(ipSettings.off_coupling_growth)&&finite(row.before_c_minus)?Math.max(ipSettings.c_minus_tolerance,ipSettings.off_coupling_growth*row.before_c_minus):null;
    ipNode(tr,'td',finite(cLimit)?`≤ ${fmt(cLimit)}`:'—');
    for(const key of ['betx','bety']){
      const value=pair(startOff?.[delta]?.beta_error_rms?.[key],row.beta_error_rms?.[key],100);
      ipNode(tr,'td',value);
    }
    ipNode(tr,'td',finite(ipSettings.off_beta_rms_tolerance)?`≤ ${(100*ipSettings.off_beta_rms_tolerance).toFixed(1)}`:'—');
  }
  const rdtBox=$('ip-rdt-values');rdtBox.replaceChildren();
  if(current?.bpm_rdt_rms){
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
}

function renderChromaticOptics(state) {
  const current=opticsReading(state);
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
  $('normal-diagnostics').textContent=[
    state.validation?`${state.validation.filter(v=>v.status==='ok').length}/${state.validation.length} validation momenta stable`:'',
    state.cache?`Response: ${state.cache}`:'',state.output?`Retained machine: ${state.output}`:''].filter(Boolean).join(' · ');
}

// Momentum is relative to the synchronous reference. Only plot recorded samples.
const momentumPlots = {
  fit: [
    ['Phase error RMS · x', r=>r.phase_error_rms?.x, 1000, '10⁻³ turns'],
    ['Phase error RMS · y', r=>r.phase_error_rms?.y, 1000, '10⁻³ turns'],
    ['Tune error ΔQx', r=>r.tune_errors?.[0]],
    ['Tune error ΔQy', r=>r.tune_errors?.[1]],
    ['Dx error RMS', r=>r.dx_error_rms_m, 1000, 'mm'],
    ['Relative βx error RMS', r=>r.beta_error_rms?.betx, 100, '%'],
    ['Relative βy error RMS', r=>r.beta_error_rms?.bety, 100, '%']
  ],
  skew: [
    ['BPM Dy RMS', r=>r.dy_rms_m, 1000, 'mm'],
    ['BPM |f₁₀₀₁| RMS', r=>r.bpm_rdt_rms?.f1001],
    ['BPM |f₁₀₁₀| RMS', r=>r.bpm_rdt_rms?.f1010],
    ['Max IP |f₁₀₀₁|', r=>r.max_ip_f1001],
    ['Max IP |f₁₀₁₀|', r=>r.max_ip_f1010],
    ['Coupling |C−|', r=>r.c_minus]
  ]
};
function momentumScans(data) {
  const state=data.chromatic_optics||{}, skew=data.ip_stages?.[skewKey]||{};
  const waist=skew.before||data.ip_context?.stage_before?.[skewKey];
  const result=data.ip_result?.after||skew.metrics;
  return {
    fit: {
      before:state.before, current:opticsReading(state), history:state.history||[],
      title:'chromatic optics correction', retained:state.status==='retained',
      done:state.status==='completed',
      note:'Phase, dispersion and tune errors use the clean optics at each momentum.'
    },
    skew: {
      before:waist, current:result, history:skew.history||[],
      title:'chromatic skew correction', done:!!data.ip_result?.after||skew.status==='completed',
      note:'Vertical dispersion and resonance driving terms across the ring and at the IPs.'
    }
  };
}
function momentumRows(reading,withCenter) {
  const rows=new Map(Object.entries(reading?.off_momentum||{}).map(([d,r])=>[Number(d),r]));
  if(withCenter&&reading)rows.set(0,reading);
  return rows;
}
const momentumPercent=d=>String(Number((100*d).toFixed(4)));
function drawMomentumPlot(spec, offsets, scan, inspect) {
  const [name,get,scale=1,unit='']=spec;
  const samples=rows=>offsets.map(d=>{
    const row=rows.get(d), value=row&&get(row);
    return finite(value)?value*scale:null;
  });
  const values=scan.series.map(samples);
  if(!values.flat().some(finite))return;
  // Keep the axes fixed when stepping through a recorded fit.
  const all=scan.rangeRows.flatMap(samples).filter(finite);
  const card=ipNode($('momentum-grid'),'article','');
  const heading=ipNode(card,'div','','ip-chart-heading');
  ipNode(heading,'h4',name);
  ipNode(heading,'small',unit);
  const chart=svg(card,'svg',{viewBox:'0 0 340 184',role:'img','aria-label':name+' vs momentum offset in percent'});
  const left=62,right=318,top=14,bottom=142;
  const extent=Math.max(...offsets.map(Math.abs))||1;
  const x=d=>left+(d/extent+1)*(right-left)/2;
  const low=Math.min(...all), high=Math.max(...all);
  const span=Math.max(0,high)-Math.min(0,low)||1;
  const min=low<0?low-span*.07:0, max=high>=0?high+span*.07:0;
  // Keep grid labels on round values, including zero for signed errors.
  const raw=Math.max((max-min)/5,1e-12), decade=10**Math.floor(Math.log10(raw));
  const step=decade*[1,2,2.5,5,10].find(n=>n*decade>=raw);
  const y=v=>bottom-(v-min)/(max-min)*(bottom-top);
  for(let i=Math.ceil(min/step);i<=Math.floor(max/step);i++){
    const v=i*step;
    svg(chart,'line',{x1:left,x2:right,y1:y(v),y2:y(v),stroke:i===0?'var(--muted)':'var(--line)'});
    svg(chart,'text',{x:left-6,y:y(v)+4,'text-anchor':'end'},Number(v.toPrecision(9)));
  }
  svg(chart,'line',{x1:x(0),x2:x(0),y1:top,y2:bottom,stroke:'#afbfcb','stroke-dasharray':'3 3'});
  const guide=svg(chart,'line',{y1:top,y2:bottom,stroke:'var(--green)',opacity:.5});
  let last=-Infinity;
  const ticks=offsets.includes(0)?offsets:[...offsets,0].sort((a,b)=>a-b);
  for(const d of ticks){
    svg(chart,'line',{x1:x(d),x2:x(d),y1:bottom,y2:bottom+4,stroke:'var(--muted)'});
    if(x(d)-last<32 || (right-x(d)<32 && d!==extent))continue;
    svg(chart,'text',{x:x(d),y:bottom+16,'text-anchor':'middle'},momentumPercent(d));
    last=x(d);
  }
  svg(chart,'text',{x:(left+right)/2,y:180,'text-anchor':'middle'},'Δδ [%]');
  const readout=ipNode(card,'div','','momentum-values');
  const fields=values.map((series,j)=>{
    const color=j?'var(--green)':'var(--input-color)';
    let path='',join=false;
    series.forEach((v,i)=>{
      if(finite(v))path+=(join?'L':'M')+x(offsets[i])+','+y(v);
      join=finite(v);
    });
    svg(chart,'path',{d:path,fill:'none',stroke:color,'stroke-width':2,'stroke-dasharray':j?'none':'5 4'});
    series.forEach((v,i)=>{
      if(!finite(v))return;
      const cx=x(offsets[i]),cy=y(v);
      if(j)svg(chart,'circle',{cx,cy,r:3.2,fill:color});
      else svg(chart,'rect',{x:cx-4,y:cy-4,width:8,height:8,fill:'white',stroke:color,'stroke-width':1.5});
    });
    return ipNode(readout,'span','');
  });
  function pick(event){
    const rect=chart.getBoundingClientRect(), px=(event.clientX-rect.left)*340/rect.width;
    inspect(offsets.reduce((a,b)=>Math.abs(x(a)-px)<=Math.abs(x(b)-px)?a:b));
  }
  chart.addEventListener('pointermove',pick);
  chart.addEventListener('pointerdown',pick);
  return d=>{
    guide.setAttribute('x1',x(d));guide.setAttribute('x2',x(d));
    fields.forEach((field,j)=>{
      const v=values[j][offsets.indexOf(d)];
      field.textContent=finite(v)?String(Number(v.toPrecision(6))):'—';
      field.title=scan.labels[j]+' at '+momentumPercent(d)+'%';
    });
  };
}

let momentumView, momentumRun, momentumUpdate, momentumOffset, momentumStep=null;
function renderMomentum(data, force=false) {
  if(!force && momentumRun===data.run_id && momentumUpdate===data.updated)return;
  if(momentumRun!==data.run_id){
    momentumView=null;momentumOffset=0;momentumStep=null;
  }
  momentumRun=data.run_id;momentumUpdate=data.updated;
  const scans=momentumScans(data);
  const available=Object.keys(scans).filter(k=>scans[k].current?.off_momentum||scans[k].before?.off_momentum);
  $('momentum').hidden=!available.length;
  if(!available.length){momentumView=null;momentumStep=null;return;}
  const view=available.includes(momentumView)?momentumView:available[0];
  for(const button of $('momentum-views').children){
    button.disabled=!available.includes(button.dataset.view);
    button.setAttribute('aria-pressed',String(button.dataset.view===view));
  }
  const scan=scans[view], grid=$('momentum-grid');
  const steps=scan.history.filter(r=>r.metrics?.off_momentum);
  const selected=steps.find(r=>r.iteration===momentumStep);
  const menu=$('momentum-history');
  menu.replaceChildren();
  if(steps.length){
    ipNode(menu,'small','Iteration');
    for(const row of steps){
      const button=ipNode(menu,'button',String(row.iteration+1));
      button.dataset.step=row.iteration;
      button.setAttribute('aria-pressed',String(row===selected));
      button.title=row.accepted===false?'Rejected · previous settings kept':'Retained optics after iteration '+(row.iteration+1);
    }
    const follow=ipNode(menu,'button',scan.done||scan.retained?'Final':'Latest');
    follow.dataset.step='';
    if(!scan.done&&!scan.retained)follow.dataset.live='true';
    follow.setAttribute('aria-pressed',String(!selected));
  }
  const reading=selected?.metrics||scan.current;
  scan.series=[scan.before,reading].map(m=>momentumRows(m,view==='skew'));
  scan.rangeRows=[scan.before,scan.current,...steps.map(row=>row.metrics)]
    .map(m=>momentumRows(m,view==='skew'));
  const iteration=selected||steps.at(-1);
  const progress=iteration?' · iteration '+(iteration.iteration+1)+(iteration.accepted===false?' (rejected)':''):'';
  let label='During '+scan.title+progress;
  if(!selected&&scan.done)label='After '+scan.title;
  if(!selected&&scan.retained)label='Input retained';
  scan.labels=['Before '+scan.title,label];
  const offsets=[...new Set(scan.rangeRows.flatMap(s=>[...s.keys()]))].filter(finite).sort((a,b)=>a-b);
  $('momentum-before').textContent=scan.labels[0];
  $('momentum-after').textContent=reading?label:'Waiting for the first iteration';
  $('momentum-note').textContent=scan.note+' Hover or tap to compare the same Δδ across plots.';
  grid.replaceChildren();
  function inspect(d){
    momentumOffset=d;
    for(const update of plots)update(d);
  }
  const plots=momentumPlots[view].map(spec=>drawMomentumPlot(spec,offsets,scan,inspect)).filter(Boolean);
  inspect(offsets.includes(momentumOffset)?momentumOffset:offsets.at(-1));
}
$('momentum-views').addEventListener('click',event=>{
  if(!event.target.dataset.view||!latest)return;
  momentumView=event.target.dataset.view;
  momentumStep=null;
  renderMomentum(latest,true);
});
$('momentum-history').addEventListener('click',event=>{
  const step=event.target.dataset.step;
  if(step===undefined||!latest)return;
  momentumStep=step===''?null:Number(step);
  // A final result belongs to the selected stage. Latest follows the live stage.
  momentumView=event.target.dataset.live?null:
    $('momentum-views').querySelector('[aria-pressed=true]').dataset.view;
  renderMomentum(latest,true);
  $('momentum-history').querySelector('[aria-pressed=true]')?.focus({preventScroll:true});
});

function render(data) {
  renderIP(data);
  renderMomentum(data);
  if(!latest&&['#ip-panel','#normal-panel','#momentum'].includes(location.hash)){
    requestAnimationFrame(()=>$(location.hash.slice(1))?.scrollIntoView());
  }
  latest=data;
  $('empty').hidden=data.available; $('dashboard').hidden=!data.available;
  if(!data.available){$('empty-detail').textContent=data.path;return;}
  const mode=data.metadata.workflow, terminal=!['waiting','in_progress'].includes(data.status);
  const now=Date.now()/1000, age=now-(data.updated||now);
  renderActivity(data,age);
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
