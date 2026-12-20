import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import assert from 'node:assert/strict';
const html=readFileSync(new URL('../../reports/adapt/comparison.html',import.meta.url),'utf8');
assert(!html.includes('__DATA__'));
assert(!/<script\s+src|<iframe|<img |\bfetch\(/.test(html));
const elements=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(([,k])=>[k,{}]));
function buttons(name,values){return values.map(v=>({dataset:{[name]:v},setAttribute(k,x){this[k]=x}}))}
const sets={'[data-panel]':buttons('panel',['ufdd','oi','fddb','extra']),'[data-mode]':buttons('mode',['pure','adapt'])};
elements.metric.value='ap50';
elements.resolution.value='family';
elements.filter.value='all';
const script=html.split('<script>')[1].split('</script>')[0];
runInNewContext(script,{document:{getElementById:k=>elements[k],querySelectorAll:k=>sets[k]}});
const keys=[...elements.model.innerHTML.matchAll(/value="(\w+)"/g)].map(([,k])=>k);
assert.equal(keys.length,22);
let n=0;
for(const model of keys){
 elements.model.value=model;
 for(const a of sets['[data-mode]']){
  elements.modes.onclick({target:a});
  assert.equal(a['aria-pressed'],'true');
  for(const metric of ['ap50','ap75']){
    elements.metric.value=metric;
    for(const filter of ['all','main','small','hold']){
     elements.filter.value=filter;
     for(const size of ['family','detail']){
      elements.resolution.value=size;
      for (const b of sets['[data-panel]']){
        elements.panels.onclick({target:b});
        assert.equal(b['aria-pressed'],'true');
        for (const field of ['explain','verdict','badge','cards','title','domain','plot','effects','weightnote','results','abtitle','ablation','coef','chips','projection','matrix','rotation','wider','baseline']){
          const v=elements[field].innerHTML||elements[field].textContent;
          assert(v&&!/NaN|undefined|Infinity|null/.test(v),field+' '+model);
        }
        assert.equal((elements.cards.innerHTML.match(/class="card"/g)||[]).length,4);
        assert.equal((elements.plot.innerHTML.match(/class="row /g)||[]).length,9);
        for(const field of ['results','wider'])assert.equal((elements[field].innerHTML.match(/<tr class=/g)||[]).length,({all:22,hold:2,small:14,main:20})[filter]);
        assert.equal((elements.ablation.innerHTML.match(/<tr class=/g)||[]).length,18);
        assert.equal((elements.matrix.innerHTML.match(/<tr>/g)||[]).length,size==='family'?9:21);
        n++;
      }
     }
    }
  }
 }
}
console.log('Verified',n,'offline dashboard states.');
