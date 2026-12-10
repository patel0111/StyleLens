"""In a Colab cell run:  %run /content/start_colab.py"""
import subprocess, sys, time, urllib.request
from google.colab.output import eval_js

subprocess.run("pkill -f 'run_app.py'; pkill -f '[ /]app.py'", shell=True)   # close earlier copies
time.sleep(2)
log = open('/content/app.log', 'w')
proc = subprocess.Popen([sys.executable, '/content/run_app.py'], cwd='/content', stdout=log, stderr=subprocess.STDOUT)
print("Starting the app, please wait (this can take a few minutes)...")
for _ in range(200):
    if proc.poll() is not None:
        break
    try:
        urllib.request.urlopen('http://127.0.0.1:7860/api/meta', timeout=2)
        print("\nAPP IS READY. Open this link:")
        print(eval_js("google.colab.kernel.proxyPort(7860)"))
        break
    except Exception:
        time.sleep(2)
else:
    print("The app did not respond in time.")
if proc.poll() is not None:
    print("The app stopped. Last messages:")
    print(open('/content/app.log').read()[-3000:])
