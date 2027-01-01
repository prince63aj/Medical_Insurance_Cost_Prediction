import React,{useState,useEffect} from 'react'
import {ChartNoAxesCombined} from 'lucide-react'
import {ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Legend} from 'recharts'
import {api,labels,money,title} from './main.jsx'
export default function Analytics({models}){
  const [axis,setAxis]=useState('age'),[region,setRegion]=useState('All regions')
  const [data,setData]=useState(),[error,setError]=useState('')
  useEffect(()=>{api('analytics').then(setData).catch(e=>setError(e.message))},[])
  if(!data) return <section className="panel">{error||'Loading data…'}</section>
  const groups=new Map()
  let total=0,count=0,smokers=0
  for(const r of data.groups[axis]){
    if(region!=='All regions' && r.region!==region)continue
    count+=r.size;total+=r.sum;if(r.smoker==='yes')smokers+=r.size
    const x=r[axis], item=groups.get(x)||{x}
    const k=r.smoker==='yes'?'Smoker':'Non-smoker'
    item[k]=((item[k]||0)*(item[k+'N']||0)+r.sum)/((item[k+'N']||0)+r.size)
    item[k+'N']=(item[k+'N']||0)+r.size
    groups.set(x,item)
  }
  const means=[...new Set(data.scores.map(r=>r.Model))].map(x=>{
    const rows=data.scores.filter(r=>r.Model===x)
    const avg=k=>rows.reduce((s,r)=>s+r[k],0)/rows.length
    return {x,MAE:avg('MAE'),RMSE:avg('RMSE'),R2:avg('R2')}
  }).sort((a,b)=>a.RMSE-b.RMSE)
  const metrics=models?[['Lowest RMSE',means[0].x],['Evaluation folds',5],['Tuning folds',3]]:
    [['Records',count.toLocaleString()],['Average charges',money(total/count)],['Smokers',(100*smokers/count).toFixed(1)+'%']]
  return <div className="grid gap-5">
    <div className="grid sm:grid-cols-3 gap-4">{metrics.map(([k,v])=><section className="panel" key={k}>
      <div className="eyebrow">{k}</div><h3>{v}</h3></section>)}</div>
    <section className="panel">
      <div className="flex items-center justify-between flex-wrap gap-4 mb-6"><h2><ChartNoAxesCombined/>{models?'Validation error':'Average observed charges'}</h2>
      {!models&&<div className="flex gap-2"><select aria-label="Group by" value={axis} onChange={e=>setAxis(e.target.value)}>
        {['age','bmi','children'].map(k=><option key={k} value={k}>{labels[k]}</option>)}</select>
        <select aria-label="Region filter" value={region} onChange={e=>setRegion(e.target.value)}>
        {['All regions','northeast','northwest','southeast','southwest'].map(k=><option key={k} value={k}>{title(k)}</option>)}</select></div>}</div>
      <ResponsiveContainer width="100%" height={340}><BarChart data={models?means:[...groups.values()].sort((a,b)=>a.x-b.x)}>
        <CartesianGrid stroke="#263344" vertical={false}/><XAxis dataKey="x" fontSize={12}/><YAxis width={55} fontSize={12} tickFormatter={n=>'$'+n/1000+'k'}/>
        <Tooltip cursor={{fill:'#263344'}} contentStyle={{background:'#101a28',borderColor:'#334455'}} formatter={money}/><Legend/>
        <Bar dataKey={models?'MAE':'Non-smoker'} fill="#51ddbe" radius={[4,4,0,0]}/>
        <Bar dataKey={models?'RMSE':'Smoker'} fill="#ad95ff" radius={[4,4,0,0]}/>
      </BarChart></ResponsiveContainer>
      <p>{models?'Nested cross-validation on the training split. Lower error is better.':'Historical charges in USD. BMI values are rounded to whole numbers. Missing bars indicate no observations.'}</p>
      {models&&<div className="overflow-x-auto"><table><thead><tr>{['Model','MAE','RMSE','R²'].map(h=><th key={h}>{h}</th>)}</tr></thead>
      <tbody>{means.map(r=><tr key={r.x}><td>{r.x}</td><td>{money(r.MAE)}</td><td>{money(r.RMSE)}</td><td>{r.R2.toFixed(3)}</td></tr>)}</tbody></table></div>}
    </section>
  </div>
}
