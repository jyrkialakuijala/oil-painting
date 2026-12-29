#!/usr/bin/env python3
"""Pictures of viewer.html from a headless Chrome with WebGPU, as a check that it works.

usage: shoot_viewer.py viewer.html PREFIX 'yaw=0.5&lamp=2' ['away=0.3' ...]"""
import asyncio, base64, json, os, shutil, subprocess, sys, tempfile, time, urllib.parse, urllib.request
import websockets

async def main():
    page, prefix, looks = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3:] or [""]
    nvidia = "/usr/share/vulkan/icd.d/nvidia_icd.json"  # with all drivers at once headless Chrome gets no memory; its compositor must be on GL
    if os.path.exists(nvidia):
        os.environ.setdefault("VK_DRIVER_FILES", nvidia)
    profile = tempfile.mkdtemp()
    chrome = subprocess.Popen(["google-chrome", "--headless=new", f"--user-data-dir={profile}", "--remote-debugging-port=0", "--no-first-run",
                               "--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=gl", "--ignore-gpu-blocklist", "--window-size=1400,1000",
                               "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = True
    try:
        port_file = os.path.join(profile, "DevToolsActivePort")
        for _ in range(100):
            if os.path.exists(port_file) and open(port_file).read().strip():
                break
            time.sleep(0.1)
        port = open(port_file).read().split()[0]
        async def look(i, h):
            nonlocal ok
            request = urllib.request.Request(f"http://127.0.0.1:{port}/json/new?about:blank", method="PUT")
            target = json.load(urllib.request.urlopen(request))
            async with websockets.connect(target["webSocketDebuggerUrl"], max_size=1 << 28) as ws:
                n = 0
                async def call(method, **params):
                    nonlocal n
                    n += 1
                    await ws.send(json.dumps(dict(id=n, method=method, params=params)))
                    while True:
                        m = json.loads(await ws.recv())
                        if m.get("id") == n:
                            return m.get("result", m)
                await call("Page.navigate", url=f"file://{page}#{h}")
                state = None
                for _ in range(60):
                    await asyncio.sleep(0.4)
                    r = await call("Runtime.evaluate", expression="[document.title, document.getElementById('data') ? 1 : 0, document.getElementById('lamp') ? document.getElementById('lamp').value : ''].join('|')")
                    state = r["result"].get("value", "")
                    if state.startswith(("error", "still")) or (state.split("|")[1:2] == ["0"] and state.split("|")[2]):
                        break
                await asyncio.sleep(0.8)
                state = (await call("Runtime.evaluate", expression="document.title"))["result"]["value"]
                ok &= state == "Oil painting"
                if "stroke=" in h:  # wait for the engine to paint that far
                    for _ in range(100):
                        r = (await call("Runtime.evaluate", expression="window.timeline ? JSON.stringify(timeline.state()) + document.getElementById('what').textContent : ''"))["result"].get("value", "")
                        if '"waiting":false' in r:
                            break
                        await asyncio.sleep(0.2)
                    else:
                        ok = False
                    print(r)
                    wanted = int(urllib.parse.parse_qs(h)["stroke"][0])
                    ok &= json.loads(r[:r.index("}") + 1])["at"] == min(wanted, int((await call("Runtime.evaluate", expression="timeline.strokes"))["result"]["value"]))
                if "play" in h:  # paint from the start for two seconds and see that it goes on
                    await call("Runtime.evaluate", expression="timeline.seek(0); timeline.play()")
                    await asyncio.sleep(2)
                    r = json.loads((await call("Runtime.evaluate", expression="JSON.stringify(timeline.state())"))["result"]["value"])
                    ok &= r["at"] > 60 or bool(r["finished"])
                    print("playing", r)
                shot = await call("Runtime.evaluate", expression="window.snapshot ? snapshot() : ''", awaitPromise=True)  # screenshots of the page miss the WebGPU canvas
                problem = (await call("Runtime.evaluate", expression="(window.problems || []).join(' ; ')"))["result"].get("value", "")
                if problem or "value" not in shot["result"]:
                    ok = False
                    print("ERROR", problem or json.dumps(shot)[:600])
                    return
                data = shot["result"]["value"].split(",", 1)[-1]
                ok &= bool(data)
                open(f"{prefix}{i}.png", "wb").write(base64.b64decode(data))
                print(f"{prefix}{i}.png  {h}  {state}")
        for i, h in enumerate(looks):
            await look(i, h)
    finally:
        chrome.terminate()
        chrome.wait()
        shutil.rmtree(profile, ignore_errors=True)
    sys.exit(0 if ok else 1)
asyncio.run(main())
