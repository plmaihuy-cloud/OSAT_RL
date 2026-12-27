
"use strict";
const fs=require("node:fs"),actual=JSON.parse(fs.readFileSync("results/results.json","utf8"));
const lines=fs.readFileSync("reference/summary.csv","utf8").trim().split(/\r?\n/),keys=lines.shift().split(",");
const ref=lines.map(l=>Object.fromEntries(l.split(",").map((x,i)=>[keys[i],x===""?null:isNaN(Number(x))?x:Number(x)])));
if(actual.rows.length!==ref.length)throw Error("Summary row count mismatch");
let maxDifference=0;
for(let i=0;i<ref.length;i++)for(const k of keys){const a=actual.rows[i][k],b=ref[i][k];if(typeof b==="number"){maxDifference=Math.max(maxDifference,Math.abs(a-b));if(Math.abs(a-b)>1e-9)throw Error("Numerical mismatch at row "+i+" field "+k);}else if(a!==b)throw Error("Value mismatch at row "+i+" field "+k);}
const stress=JSON.parse(fs.readFileSync("reference/stress.json","utf8"));
for(let i=0;i<stress.length;i++)for(const k of Object.keys(stress[i]))if(Math.abs(actual.misspecification[i][k]-stress[i][k])>1e-9)throw Error("Stress mismatch");
console.log(JSON.stringify({reference_rows:ref.length,max_absolute_difference:maxDifference,stress_rows:stress.length,passed:true},null,2));

