import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import assert from 'node:assert/strict';
const html=readFileSync(new URL('../../reports/l4/comparison.html',import.meta.url),'utf8');
assert(!html.includes('__DATA__'));
assert(!/<script\s+src|<iframe|<img |\bfetch\(/.test(html));
const elements=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(([,k])=>[k,{}]));
const buttons=['ufdd','oi','fddb256'].map(s=>({dataset:{s},setAttribute(k,v){this[k]=v}}));
elements.metric.value='ap50';
elements.resolution.value='family';
elements.filter.value='all';
const script=html.split('<script>')[1].split('</script>')[0];
runInNewContext(script,{document:{getElementById:k=>elements[k],querySelectorAll:()=>buttons}});
const keys=[...elements.model.innerHTML.matchAll(/value="(\w+)"/g)].map(match=>match[1]);
assert.equal(keys.length,21);
let n=0;
for(const k of keys){
 elements.model.value=k;
 for(const metric of ['ap50','ap75']){
  elements.metric.value=metric;
  for(const b of buttons){
   for(const filter of ['all','held','small']){
    elements.filter.value=filter;
    for(const size of ['family','weight']){
     elements.resolution.value=size;
     elements.panels.onclick({target:b});
     assert.equal(b['aria-pressed'],'true');
     for(const name of ['cards','status','plot','dataset','models','arms','detail','path','map','rot','follow','public','conclusion']){
       const x=elements[name].innerHTML||elements[name].textContent;
       assert(x&&!/undefined|NaN|Infinity|null/.test(x),name);
     }
     assert.equal((elements.map.innerHTML.match(/<tr>/g)||[]).length,size==='family'?9:22);
     for(const name of ['models','public'])assert.equal((elements[name].innerHTML.match(/<tr class=/g)||[]).length,({all:21,held:17,small:14})[filter]);
     assert.equal((elements.arms.innerHTML.match(/<tr class=/g)||[]).length,12);
     n++;
    }
   }
  }
 }
}
console.log('Verified',n,'interactive states.');
