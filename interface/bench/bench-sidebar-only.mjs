import fs from "fs";
import { createRequire } from "module";
const require = createRequire(import.meta.url);
const puppeteer = require("puppeteer-core");
function stats(arr){const a=[...arr].filter(Number.isFinite).sort((x,y)=>x-y);const n=a.length;if(!n)return{n:0};const q=p=>{const i=(n-1)*p,lo=Math.floor(i),hi=Math.ceil(i);return lo===hi?a[lo]:a[lo]*(hi-i)+a[hi]*(i-lo)};return{n,min:a[0],max:a[n-1],median:q(0.5),p90:q(0.9)};}
function fmt(s){return !s||!s.n?"n=0":`n=${s.n} median=${s.median.toFixed(3)} p90=${s.p90.toFixed(3)} min=${s.min.toFixed(3)} max=${s.max.toFixed(3)}`;}
const edge="C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
const browser=await puppeteer.launch({executablePath:edge,headless:true,args:["--headless=new","--disable-gpu"],defaultViewport:{width:1280,height:900}});
const page=await browser.newPage();
await page.goto("http://127.0.0.1:3847/",{waitUntil:"domcontentloaded",timeout:60000});
await page.waitForFunction(()=>window.__BENCH&&window.__BENCH.seedManyChats);
console.log("seeding...");
const seeded=await page.evaluate(()=>window.__BENCH.seedManyChats(5000));
console.log("seeded",seeded);
const frames=[],l16=[],l33=[];
const RUNS=11;
for(let i=0;i<RUNS;i++){
  const snap=await page.evaluate(()=>window.__BENCH.scrollChatList({steps:50,settleMs:12}));
  frames.push(...(snap.frames||[]));
  l16.push(snap.longFrames16||0); l33.push(snap.longFrames33||0);
  process.stdout.write(`run ${i+1}/${RUNS}\r`);
}
const report={at:new Date().toISOString(),sidebar_chat_list_scroll:{chats:seeded.n,runs:RUNS,frame_ms:stats(frames),longFrames16_per_run:stats(l16),longFrames33_per_run:stats(l33)}};
console.log("\nframes",fmt(report.sidebar_chat_list_scroll.frame_ms));
console.log("long16",fmt(report.sidebar_chat_list_scroll.longFrames16_per_run));
console.log("long33",fmt(report.sidebar_chat_list_scroll.longFrames33_per_run));
let prev={}; try{prev=JSON.parse(fs.readFileSync("data/bench-report.json","utf8"));}catch{}
prev.sidebar=report; prev.updatedAt=report.at;
fs.writeFileSync("data/bench-report.json",JSON.stringify(prev,null,2));
fs.writeFileSync("data/bench-sidebar-summary.md", `# Sidebar 5k scroll\n\n| metric | n | median | p90 | min | max |\n|---|---:|---:|---:|---:|---:|\n| frame_ms | ${report.sidebar_chat_list_scroll.frame_ms.n} | ${report.sidebar_chat_list_scroll.frame_ms.median.toFixed(3)} | ${report.sidebar_chat_list_scroll.frame_ms.p90.toFixed(3)} | ${report.sidebar_chat_list_scroll.frame_ms.min.toFixed(3)} | ${report.sidebar_chat_list_scroll.frame_ms.max.toFixed(3)} |\n| long>18 /run | ${report.sidebar_chat_list_scroll.longFrames16_per_run.n} | ${report.sidebar_chat_list_scroll.longFrames16_per_run.median} | ${report.sidebar_chat_list_scroll.longFrames16_per_run.p90} | ${report.sidebar_chat_list_scroll.longFrames16_per_run.min} | ${report.sidebar_chat_list_scroll.longFrames16_per_run.max} |\n`);
await browser.close();
console.log("done");
