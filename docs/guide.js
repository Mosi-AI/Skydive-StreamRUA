'use strict'
const root=document.documentElement
const url=new URL(location.href)
let language=url.searchParams.get('lang')
try{
  language ||= localStorage.getItem('streamrua.lang')
  root.dataset.theme=localStorage.getItem('streamrua.theme') || (matchMedia('(prefers-color-scheme:dark)').matches?'dark':'light')
}catch{}
const button=document.getElementById('switchLang')
function show(zh){
  root.lang=zh?'zh-CN':'en'
  document.title=(zh?'本地运行指南':'Local guide')+' · Skydive StreamRUA'
  button.textContent=zh?'EN':'中文'
  button.setAttribute('aria-label',zh?'Read in English':'切换到中文')
}
show((language || navigator.language).startsWith('zh'))
button.onclick=()=>{
  const zh=root.lang==='en'
  const section=document.querySelector('nav a[aria-current]')?.hash
  show(zh)
  try{localStorage.setItem('streamrua.lang',root.lang)}catch{}
  url.searchParams.set('lang',zh?'zh':'en')
  url.hash=location.hash
  history.replaceState(null,'',url)
  if(section)document.querySelector(section).scrollIntoView({behavior:'instant'})
}
const links=Array.from(document.querySelectorAll('nav a'))
function navigation(){
  const active=links.findLast(a=>document.querySelector(a.hash).getBoundingClientRect().top<130)||links[0]
  for(const a of links){
    if(a===active)a.setAttribute('aria-current','location')
    else a.removeAttribute('aria-current')
  }
}
window.addEventListener('scroll',navigation,{passive:true})
navigation()
