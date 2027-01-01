import React, {useState, useEffect} from 'react'
import {createRoot} from 'react-dom/client'
import {Activity, ArrowDownToLine, ArrowDownRight, ArrowUpRight, ChartNoAxesCombined,
  CircleUserRound, Copy, GitCompareArrows, LayoutDashboard, Layers, RotateCcw,
  SlidersHorizontal, ChevronDown, Info, TriangleAlert} from 'lucide-react'
const Analytics=React.lazy(()=>import('./Analytics.jsx'))
import './style.css'

const initial = {age:35, bmi:26, sex:'female', children:1, smoker:'no', region:'northeast'}
const labels = {age:'Age', bmi:'BMI', sex:'Sex', children:'Children', smoker:'Smoking status', region:'Region'}
const tabs = [['Estimator',LayoutDashboard],['Compare',GitCompareArrows],['Insights',ChartNoAxesCombined],['Models',Layers]]
const money = n => n.toLocaleString('en-US',{style:'currency',currency:'USD'})
const title = s => String(s).replace(/^./,c=>c.toUpperCase())
const hosted = import.meta.env.VITE_HOSTED === "true"
const login = !hosted && new URLSearchParams(location.hash.slice(1)).get('login')
history.replaceState(null,'',location.pathname)
const session = login ? fetch('/local/session',{method:'POST',headers:{'X-Launch-Code':login}}) : Promise.resolve()
async function api(path, body, signal){
  await session
  const res = await fetch('/v1/'+path,{signal,method:body?'POST':'GET',
    headers:{'X-ChargeScope':'browser','Content-Type':'application/json'},body:JSON.stringify(body)})
  if(res.status===401) throw Error(hosted ? 'Open the dashboard directly in a current browser and reload.' : 'Open the one-time link printed by serve_ui.py. Restart it for a new link.')
  if(!res.ok) throw Error('Request failed ('+res.status+'). Check the local service and try again.')
  return path==='report'?res.blob():res.json()
}

function Profile({person,set,alternative=false}){
  const change = (name,value)=>set({...person,[name]:value})
  const options = (name,items)=><fieldset><legend>{labels[name]}</legend>
    <div className="options">{items.map(v=><button key={v} aria-pressed={person[name]===v}
      onClick={()=>change(name,v)}>{title(v)}</button>)}</div></fieldset>
  const slider=(name,min,max,step,unit)=><label className="block">
    <span className="flex justify-between items-center">{labels[name]}
    <span className="number"><input type="number" aria-label={labels[name]} min={min} max={max} step={step}
      key={person[name]} defaultValue={person[name]} onKeyDown={e=>{if(e.key==='Enter')e.target.blur()}}
      onBlur={e=>{const n=e.target.valueAsNumber
        if(e.target.validity.valid && Number.isFinite(n)) change(name,n)
        else e.target.value=person[name]}}/>{unit}</span></span>
    <input aria-label={labels[name]+' slider'} type="range" min={min} max={max} step={step}
      value={person[name]} style={{'--fill':(person[name]-min)/(max-min)*100+'%'}}
      onChange={e=>change(name,Number(e.target.value))}/>
    <span className="flex justify-between limits"><span>{min}</span><span>{max}</span></span>
  </label>
  return <section className="panel profile">
    <div className="flex items-center justify-between"><h2><CircleUserRound/>{alternative?'Alternative':'Your profile'}</h2>
    <button className="quiet" onClick={()=>set(initial)}><RotateCcw size={14}/>Reset</button></div>
    {slider('age',18,64,1,'yrs')}
    {options('sex',['female','male'])}
    {slider('bmi',10,70,.01,'kg/m²')}
    {options('children',[0,1,2,3,4,5])}
    {options('smoker',['no','yes'])}
    <label>Region<div className="relative"><select value={person.region} onChange={e=>change('region',e.target.value)}>
      {['northeast','northwest','southeast','southwest'].map(v=><option key={v} value={v}>{title(v)}</option>)}
    </select><ChevronDown className="absolute right-3 top-5 pointer-events-none" size={16}/></div></label>
  </section>
}

function Wave(){
  return <svg className="wave" viewBox="0 0 420 220" fill="none" aria-hidden="true" preserveAspectRatio="none">
  {Array.from({length:40},(_,i)=><path key={i} stroke={i<24?'#42e6cb':'#73bafb'} strokeWidth=".9"
    opacity={.75-i*.012} d={'M0 '+(102+i*2)+' C95 '+(80+i*4)+' 110 '+(230-i*5)+' 193 '+(110-i)+' S310 '+(5+i*6)+' 435 '+(112-i*2)}/>)}
  </svg>
}

function Hero({data,label='Estimated charges',compact=false}){
  return <section className={'hero panel '+(compact?'compact':'')} aria-live="polite">
    <Wave/><div className="relative"><div className="eyebrow">{label}</div>
    <div className="amount">{data?money(data.estimate_usd):'Calculating…'}</div>
    {data && <><div className="interval"><span>{data.coverage_target*100}% prediction interval</span>
      <strong>{money(data.lower_usd)} – {money(data.upper_usd)}</strong></div>
      {data.bmi_extrapolation&&<div className="warning">BMI outside training range. Reliability may be lower.</div>}</>}
    </div></section>
}

function Factors({data}){
  if(!data) return <section className="panel">Calculating contributions…</section>
  const rows=Object.entries(data.contributions).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]))
  const max=Math.max(1,Math.abs(rows[0][1]))
  return <section className="panel factors">
    <div className="flex flex-wrap justify-between items-center gap-3">
    <h2><SlidersHorizontal/>Cost breakdown</h2>
    <div className="legend flex gap-4"><span><i/>Decrease</span><span><i/>Increase</span></div></div>
    <p>Compared with <b>{money(data.baseline)}</b>, the average estimate for 32 reference profiles.</p>
    <div className="bars">{rows.map(([k,v])=><div key={k} className={'row '+(v<0?'down':'up')}>
      <span>{labels[k]}</span><div className="track"><div style={{width:Math.abs(v)/max*100+'%'}}/></div>
      <strong>{v<0?<ArrowDownRight/>:<ArrowUpRight/>}{money(Math.abs(v))}</strong>
    </div>)}</div>
    <div className="foot"><Info size={15}/>SHAP values explain this prediction. They do not establish cause and effect.</div>
  </section>
}

function useEstimate(person,enabled,details){
  const [result,setResult]=useState({})
  const [retry,reload]=useState(0)
  useEffect(()=>{
    if(!enabled)return
    const controller=new AbortController()
    const timer=setTimeout(()=>{
      api(details?'predict?details=true':'predict',person,controller.signal)
        .then(data=>setResult({person,data})).catch(e=>{
          if(!controller.signal.aborted)setResult({person,error:e.message})
        })
    },270)
    return ()=>{clearTimeout(timer);controller.abort()}
  },[person,enabled,details,retry])
  return {...(result.person===person?result:{}),retry:()=>{setResult({});reload(retry+1)}}
}

function App(){
  const [tab,setTab]=useState(0),[person,setPerson]=useState(initial),[alt,setAlt]=useState({...initial,smoker:'yes'})
  const base=useEstimate(person,true,true),other=useEstimate(alt,tab===1,false)
  const [busy,setBusy]=useState(false),[failure,setFailure]=useState('')
  const error=base.error||(tab===1&&other.error)||failure
  async function download(){
    setBusy(true);setFailure('')
    try{
      const url=URL.createObjectURL(await api('report',person))
      const a=document.createElement('a')
      a.href=url;a.download='ChargeScope-estimate.pdf';a.click()
      setTimeout(()=>URL.revokeObjectURL(url),10000)
    }catch(e){setFailure(e.message)}finally{setBusy(false)}
  }
  const delta=base.data&&other.data?other.data.estimate_usd-base.data.estimate_usd:null
  return <>
    <header><div className="wrap flex items-center justify-between">
      <div className="brand"><span><Activity strokeWidth={2.6}/></span>ChargeScope</div>
      <nav>{tabs.map(([name,Icon],i)=><button key={name} aria-current={i===tab?'page':undefined}
        onClick={()=>setTab(i)}><Icon/>{name}</button>)}</nav>
      <div className="status"><i/>{hosted?"Public demo":"Local workspace"}</div>
    </div></header>
    <main className="wrap">
      <div className="heading flex justify-between items-center gap-3 flex-wrap">
        <div><h1>{['Insurance estimate','Compare profiles','Dataset insights','Model comparison'][tab]}</h1>
        <p>{['Adjust your profile to explore predicted medical charges.',
          'Edit an alternative profile while keeping your original estimate.',
          'Explore charges by region, smoking status and personal characteristics.',
          'Compare the four regression models evaluated on the same folds.'][tab]}</p></div>
        {tab===0&&<button className="primary" disabled={!base.data||busy} onClick={download}><ArrowDownToLine/>{busy?'Preparing…':'Download PDF'}</button>}
        {tab===1&&<button className="primary" onClick={()=>setAlt({...person})}><Copy/>Copy original</button>}
      </div>
      {error&&<div role="alert" className="panel warning flex gap-3 mb-4"><TriangleAlert/>{error}
        <button onClick={()=>{setFailure('');base.retry();other.retry()}}>Retry</button></div>}
      {tab<2?<div className="layout">
        <Profile key={tab} alternative={tab===1} person={tab?alt:person} set={tab?setAlt:setPerson}/>
        {tab===0?<><Hero data={base.data}/><Factors data={base.data}/></>:<>
          <div className="grid gap-3">
            <Hero compact label="Original estimate" data={base.data}/>
            <Hero compact label="Alternative estimate" data={other.data}/>
          </div>
          <section className="panel"><h2><GitCompareArrows/>Change in charges</h2>
            <h3>{delta===null?'Calculating…':(delta>0?'+':'')+money(delta)}</h3>
            {Object.keys(labels).filter(k=>person[k]!==alt[k]).map(k=><p key={k}>{labels[k]}: {title(person[k])} → {title(alt[k])}</p>)}
            {delta===0&&<p>The two profiles have the same estimated charges.</p>}
          </section></>}
      </div>:<React.Suspense fallback={<p>Loading charts?</p>}><Analytics models={tab===3}/></React.Suspense>}
      <footer>Estimates in USD from historical data. Individual charges can fall outside the prediction interval. This is not an insurance quote.</footer>
    </main></>
}
createRoot(document.getElementById('root')).render(<App/>)

export {api,labels,money,title}
