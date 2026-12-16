// Smoke test a new, explicitly launched loopback bench live session.
import { launch } from "./launch.mjs"
import { strict as assert } from "node:assert"
import { join } from "node:path"
const [url,folder]=process.argv.slice(2)
const origin=new URL(url)
assert.equal(origin.hostname,"127.0.0.1")
assert.equal(origin.protocol,"http:")
const browser=await launch()
try {
  const page=await browser.newPage({viewport:{width:1260,height:870}})
  const errors=[]
  page.on("pageerror",error=>errors.push(String(error)))
  await page.goto(url)
  await page.waitForFunction(()=>document.querySelector("#image").naturalWidth>0)
  assert.equal(await page.evaluate(async()=>{
    await document.fonts.ready
    return document.fonts.check('16px Han','接管') && [...document.fonts].some(font=>font.family==="Han" && font.status==="loaded")
  }), true)
  const choices=page.locator("#choices button")
  assert.ok(await choices.count()>=2)
  await page.screenshot({path:join(folder,"ready.png")})
  await choices.nth(0).click()
  await page.waitForFunction(()=>document.querySelector("#owner").textContent.endsWith("v1"),null,{timeout:120000})
  await page.waitForTimeout(850)
  await page.screenshot({path:join(folder,"motion.png")})
  await page.locator("textarea").fill(process.env.STREAMRUA_LIVE_TEXT || await choices.nth(1).textContent())
  await page.locator("#send").click()
  await page.waitForFunction(()=>document.querySelector("#req").textContent.endsWith("v2"))
  await page.screenshot({path:join(folder,"pending.png")})
  await page.waitForFunction(()=>document.querySelector("#owner").textContent.endsWith("v2"),null,{timeout:120000})
  await page.waitForFunction(()=>document.querySelector("#control").textContent!=="—")
  for(const id of ["delta","line","control"]){
    assert.match(await page.locator("#"+id).textContent(),/^[0-9.]+ (ms|s)$/)
  }
  await page.screenshot({path:join(folder,"handover.png")})
  await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("已锁定"),null,{timeout:120000})
  assert.equal(await page.locator("#send").isDisabled(),true)
  await page.setViewportSize({width:390,height:850})
  assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth))
  await page.screenshot({path:join(folder,"phone.png"),fullPage:true})
  assert.deepEqual(errors,[])
  console.log("Web submission, v1 -> v2 while moving, gripper lock and mobile layout checked")
}finally{await browser.close()}
