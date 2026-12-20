// Exercise the offline dashboard state logic, with no browser or network dependency.
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
import assert from "node:assert/strict";

const html = readFileSync(new URL("../../reports/robust/comparison.html",import.meta.url),"utf8");
assert(!html.includes("__DATA__"));
const script = html.split("<script>")[1].split("</script>")[0];
const nodes = Object.fromEntries(["set","order","scope","axes","rows","stats","range","info","timing","alarm","alarms","legend"].map(k => [k,{
  value:"",options:[{},{}],
  set innerHTML(s){this.content=s;if(k==="set")this.value=s.match(/value="([^"]*)"/)[1]},
  get innerHTML(){return this.content}
}]));
const context={document:{getElementById:key=>nodes[key]}};
runInNewContext(script,context);
assert(nodes.stats.innerHTML.includes("85.6226%"));
let n=0;
for(const [,panel] of nodes.set.innerHTML.matchAll(/value="([^"]+)"/g)){
  nodes.set.value=panel;
  nodes.set.onchange();
  for(const [,axis] of nodes.axes.innerHTML.matchAll(/data-axis="([^"]+)"/g)){
    for (const scope of (nodes.scope.options[1].disabled ? ["all","main","abl"]:["all","main","abl","factor"])) for (const order of ["ap","list"]){
      nodes.scope.value=scope;
      nodes.order.value=order;
      nodes.axes.onclick({target:{dataset:{axis}}});
      assert(!/NaN|undefined|Infinity/.test(nodes.rows.innerHTML+nodes.stats.innerHTML+nodes.timing.innerHTML));
      assert.equal((nodes.rows.innerHTML.match(/class="pick"/g)||[]).length,scope==="factor"?0:1);
      n++;
    }
  }
}
assert.equal(n,130);
console.log("Checked",n,"dashboard states");
