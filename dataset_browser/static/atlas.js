'use strict';
const $ = id => document.getElementById(id);
const number = new Intl.NumberFormat('cs-CZ');
const fmt = n => number.format(n);
const icon = name => '<i aria-hidden="true" class="ic i-'+name+'"></i>';
const species = {
  LynxID2025:{name:'Rysi',one:'Rys',cover:1638},
  SalamanderID2025:{name:'Mloci',one:'Mlok',cover:4440},
  SeaTurtleID2022:{name:'Mořské želvy',one:'Mořská želva',cover:10512},
  TexasHornedLizards:{name:'Ještěři',one:'Ještěr',cover:15476}
};
const views = {top:'Shora',right:'Zprava',left:'Zleva',back:'Zezadu',front:'Zepředu',unknown:'Neurčený',bottom:'Zespodu',down:'Dolů',topleft:'Shora zleva',topright:'Shora zprava'};
const layers = {original:'Originál',body:'Výřez těla',mask:'Maska těla',spots:'Mapa skvrn',head:'Detail hlavy'};
const picks = [4440,7359,1638,15476,5513,10512,1690,15265,5641,7347,179,15389];
const photo = (id,layer='original',size=480) => '/photo/'+id+'?size='+size+'&layer='+layer;
const PAGE = 24;
let rows=[], byID=new Map(), filtered=[], current=null, detailLayer='original', compact=false;
let bookmarks=new Set();
try {bookmarks=new Set(JSON.parse(localStorage.getItem('fauna.bookmarks')||'[]'));compact=localStorage.getItem('fauna.compact')==='1';} catch {}
const state={species:'',split:'',view:'',layer:'original',q:'',saved:false,page:1,group:''};
const esc = s => String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const clean = s => s.toLocaleLowerCase('cs').normalize('NFD').replace(/[\u0300-\u036f]/g,'');
const listTitle = () => state.saved?'Uložené fotografie':species[state.species]?.name||'Všechny fotografie';

function readUrl() {
  const p=new URLSearchParams(location.search);
  state.species=Object.hasOwn(species,p.get('species'))?p.get('species'):'';
  state.split=['train','test'].includes(p.get('split'))?p.get('split'):'';
  state.view=Object.hasOwn(views,p.get('view'))?p.get('view'):'';
  state.layer=Object.hasOwn(layers,p.get('layer'))?p.get('layer'):'original';
  state.q=p.get('q')||'';state.group=p.get('group')||'';state.saved=p.get('saved')==='1';
  state.page=Math.max(1,parseInt(p.get('page'),10)||1);
  return p.has('id') ? byID.get(Number(p.get('id'))) : null;
}
function writeUrl(id=null){
  const p=new URLSearchParams();
  for(const k of ['species','split','view','q','group'])if(state[k])p.set(k,state[k]);
  if(state.saved)p.set('saved','1');
  if(state.layer!=='original')p.set('layer',state.layer);
  if(state.page>1)p.set('page',state.page);
  if(id!==null)p.set('id',id);
  history.replaceState(null,'',location.pathname+(p.size?'?'+p:''));
}
function closeNav(){document.body.classList.remove('nav-open');}
function change(values, scroll=false){
  Object.assign(state,{page:1},values);closeNav();render();
  if(scroll)$('title').scrollIntoView({block:'start'});
}
function reset(saved=false,selected=''){
  change({species:selected,split:'',view:'',q:'',group:'',layer:'original',saved});
}
function saveID(id){
  if(bookmarks.has(id))bookmarks.delete(id);else bookmarks.add(id);
  try {localStorage.setItem('fauna.bookmarks',JSON.stringify([...bookmarks]));} catch {}
  render();if(current)show(current,detailLayer);
}
function render(){
  const q=clean(state.q.trim()).replace(/^#/,'');
  const selected=rows.filter(r=>(!state.saved||bookmarks.has(r.id))&&(!state.species||r.dataset===state.species)&&(!state.split||r.split===state.split)&&(!state.view||r.view===state.view)&&r.layers.includes(state.layer)&&(!state.group||r.identity===state.group||r.cluster===state.group));
  filtered=q?selected.filter(r=>/^\d+$/.test(q)?String(r.id)===q:r.searchText.includes(q)):selected;
  const pages=Math.max(1,Math.ceil(filtered.length/PAGE));state.page=Math.min(state.page,pages);
  $('search').value=state.q;$('split').value=state.split;$('view').value=state.view;$('layer').value=state.layer;
  $('all').classList.toggle('chosen',!state.saved&&!state.species);
  $('saved').classList.toggle('chosen',state.saved);$('savedN').textContent=fmt(bookmarks.size);
  for(const b of $('speciesNav').children)b.classList.toggle('chosen',b.dataset.s===state.species);
  const title=state.group?(state.group.startsWith('cluster_')?'Predikovaný shluk':'Stejný jedinec'):listTitle();
  $('title').textContent=title;$('crumb').textContent=title==='Všechny fotografie'?'Fotografie':title;
  $('resultN').textContent=fmt(filtered.length);
  $('clear').hidden=!(state.split||state.view||state.layer!=='original'||state.q||state.group);
  $('empty').hidden=filtered.length>0;
  $('emptyHint').textContent=state.saved&&!bookmarks.size?'Fotografii uložíte pomocí záložky na náhledu.':'Zkuste jiný filtr nebo vyhledávací dotaz.';
  $('pager').hidden=!filtered.length;$('prev').disabled=state.page<=1;$('next').disabled=state.page>=pages;
  $('range').textContent=state.page+' / '+fmt(pages);
  $('regular').setAttribute('aria-pressed',String(!compact));$('compact').setAttribute('aria-pressed',String(compact));
  $('grid').className='grid'+(compact?' small':'')+(state.layer==='original'?'':' analytical');
  $('grid').innerHTML=filtered.slice((state.page-1)*PAGE,state.page*PAGE).map((r,idx)=>{
    const animal=species[r.dataset].one, saved=bookmarks.has(r.id);
    return '<article class="card"><button class="card-main" data-id="'+r.id+'" aria-label="Otevřít '+animal+' #'+r.id+'"><div class="card-photo"><img loading="'+(idx<6?'eager':'lazy')+'" src="'+photo(r.id,state.layer)+'" alt="'+animal+' #'+r.id+'"></div><div class="caption"><div><strong>'+animal+' <span>#'+r.id+'</span></strong><small>'+esc(views[r.view]||r.view)+'</small></div><span class="pill '+r.split+'">'+(r.split==='train'?'Trénink':'Test')+'</span></div></button><button class="savephoto" data-save="'+r.id+'" aria-label="'+(saved?'Odebrat z uložených':'Uložit fotografii')+'" aria-pressed="'+saved+'">'+icon(saved?'bookmark-fill':'bookmark')+'</button></article>';
  }).join('');
  const cover=state.species?species[state.species].cover:7327;
  if($('heroPic').dataset.id!==String(cover)){
    $('heroPic').src=photo(cover,'original',1100);$('heroPic').dataset.id=cover;
    $('heroCredit').textContent=species[byID.get(cover).dataset].one+' · #'+cover;
  }
  writeUrl(current?.id??null);
}
function show(r,layer=state.layer){
  current=r;detailLayer=r.layers.includes(layer)?layer:'original';
  $('full').src=photo(r.id,detailLayer,2000);$('full').alt=species[r.dataset].one+' #'+r.id+' · '+layers[detailLayer];
  $('detailSpecies').textContent=species[r.dataset].one;$('detailID').textContent='Snímek #'+r.id;
  $('layerbuttons').innerHTML=r.layers.map(l=>'<button data-l="'+l+'" aria-pressed="'+(l===detailLayer)+'">'+layers[l]+'</button>').join('');
  const facts=[['Dataset',r.dataset],['Sada',r.split==='test'?'Testovací':'Tréninková'],['Pohled',views[r.view]||r.view]];
  if(r.identity)facts.push(['Známá identita',r.identity]);
  if(r.cluster)facts.push(['Predikovaný shluk',r.cluster]);
  if(r.date)facts.push(['Datum pořízení',r.date]);
  $('meta').innerHTML=facts.map(([k,v])=>'<dt>'+k+'</dt><dd>'+esc(v)+'</dd>').join('');
  const group=r.identity||r.cluster;
  $('group').hidden=!group;
  if(group){const n=rows.filter(i=>i.dataset===r.dataset&&(i.identity===group||i.cluster===group)).length;
    $('group').textContent=(r.identity?'Fotky jedince':'Fotky ve shluku')+' ('+fmt(n)+')';}
  const saved=bookmarks.has(r.id);$('mark').innerHTML=icon(saved?'bookmark-fill':'bookmark')+(saved?'Odebrat z uložených':'Uložit fotografii');
  $('source').href='/source/'+r.id;
  const idx=filtered.indexOf(r);$('backImage').disabled=idx<=0;$('forwardImage').disabled=idx<0||idx>=filtered.length-1;
  if(!$('detail').open)$('detail').showModal();
  writeUrl(r.id);
}
function move(delta){
  if(!current)return;const idx=filtered.indexOf(current),r=filtered[idx+delta];if(idx<0||!r)return;
  state.page=Math.floor((idx+delta)/PAGE)+1;render();show(r,detailLayer);
}
function closeDetail(){current=null;$('detail').close();writeUrl();}
$('all').onclick=()=>reset();$('saved').onclick=()=>reset(true);
$('speciesNav').onclick=e=>{const b=e.target.closest('[data-s]');if(b)reset(false,b.dataset.s);};
$('hamb').onclick=()=>document.body.classList.toggle('nav-open');$('shade').onclick=closeNav;
$('clear').onclick=()=>reset(state.saved,state.species);
for(const k of ['split','view','layer'])$(k).onchange=e=>change({[k]:e.target.value});
$('search').oninput=e=>change({q:e.target.value});
$('prev').onclick=()=>change({page:state.page-1},true);$('next').onclick=()=>change({page:state.page+1},true);
for(const k of ['regular','compact'])$(k).onclick=()=>{compact=k==='compact';try{localStorage.setItem('fauna.compact',compact?'1':'0');}catch{}render();};
$('grid').onclick=e=>{const b=e.target.closest('button');if(!b)return;if(b.hasAttribute('data-save'))saveID(Number(b.dataset.save));else show(byID.get(Number(b.dataset.id)));};
$('heroLink').onclick=()=>{const r=byID.get(Number($('heroPic').dataset.id));if(r)show(r,'original');};
$('layerbuttons').onclick=e=>{if(e.target.dataset.l)show(current,e.target.dataset.l);};
$('close').onclick=closeDetail;$('detail').oncancel=e=>{e.preventDefault();closeDetail();};
$('detail').onclick=e=>{if(e.target===$('detail')){const b=e.target.getBoundingClientRect();if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)closeDetail();}};
$('backImage').onclick=()=>move(-1);$('forwardImage').onclick=()=>move(1);$('mark').onclick=()=>saveID(current.id);
$('group').onclick=()=>{const r=current;closeDetail();change({species:r.dataset,split:'',view:'',q:'',layer:'original',saved:false,group:r.identity||r.cluster},true);};
document.addEventListener('keydown',e=>{
  if(e.altKey||e.ctrlKey||e.metaKey)return;
  if($('detail').open){if(e.key==='ArrowLeft')move(-1);if(e.key==='ArrowRight')move(1);return;}
  if(e.key==='Escape')closeNav();
  if(e.key==='/'&&!['INPUT','SELECT'].includes(document.activeElement.tagName)){e.preventDefault();$('search').focus();}
});
async function start(){
  const res=await fetch('/api/catalog');if(!res.ok)throw Error(res.status);
  const data=await res.json();byID=new Map(data.map(r=>[r.id,r]));
  const groups=Object.groupBy?Object.groupBy(data,r=>r.dataset):data.reduce((g,r)=>{(g[r.dataset]||=[]).push(r);return g;},{});
  for(const r of data)r.searchText=clean([r.id,r.identity,r.cluster,r.dataset,species[r.dataset].name,species[r.dataset].one,r.path.split('/').pop()].join(' '));
  const curated=new Set(picks);rows=picks.map(i=>byID.get(i)).filter(Boolean);
  const lists=Object.values(groups).map(list=>list.filter(r=>!curated.has(r.id)));
  for(let i=0;i<Math.max(...lists.map(l=>l.length));i++)for(const list of lists)if(list[i])rows.push(list[i]);
  $('speciesNav').innerHTML=Object.entries(species).map(([s,v])=>'<button class="speciesbtn" data-s="'+s+'"><img src="'+photo(v.cover)+'" alt="">'+v.name+'<span>'+fmt(groups[s].length)+'</span></button>').join('');
  $('view').innerHTML='<option value="">Všechny pohledy</option>'+Object.entries(views).map(([v,t])=>'<option value="'+v+'">'+t+'</option>').join('');
  $('heroCount').textContent=fmt(rows.length)+' fotografií  ·  4 druhy zvířat';
  const r=readUrl();render();if(r)show(r);
}
start().catch(()=>{$('heroCount').textContent='Načtení katalogu se nezdařilo. Obnovte stránku.';});
