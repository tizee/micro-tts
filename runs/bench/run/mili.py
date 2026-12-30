"""Ask the mili-yomi-zh model (Apache-2.0) how characters read. Development only, never shipped."""
import subprocess
def ask(lines):
    p = subprocess.run(['.cache/mili/target/release/reader', '.cache/mili/yomi.gguf'], input='\n'.join(lines) + '\n', capture_output=True, text=True, check=True)
    out = [[None if x == '-' else (x.split(':')[0], float(x.split(':')[1])) for x in l.split()] for l in p.stdout.splitlines()]
    assert len(out) == len(lines) and all(len(a) == len(b) for a, b in zip(out, lines)); return out
