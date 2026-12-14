
const links=[...document.querySelectorAll("a[data-i]")], el=id=>document.getElementById(id)
let index=0
function show(i){
  index=(i+links.length)%links.length
  const link=links[index]
  links.forEach(a=>a.closest('tr').classList.toggle('selected',a===link))
  el('gif').src=el('original').href=link.href
  el('scene').textContent=(index+1)+' / 9　'+link.textContent
}
links.forEach((a,i)=>a.onclick=e=>{ e.preventDefault();show(i);el('viewer').scrollIntoView({block:'center'}) })
el('prev').onclick=()=>show(index-1)
el('next').onclick=()=>show(index+1)
show(0)
