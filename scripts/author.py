"""Generate an independent bank of evaluation phrasings with the original local Qwen4.
This does not use any examples, adapter, audio, history, screenshots, text from the console, or remote model.
Keep the raw answers for audit. A separate reviewed template file fixes the final evaluation.
"""
from pathlib import Path
import sys,tempfile,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from livecu.engine import Qwen,ROOT,check_gpus
jobs=[
 ('informal','正在用电脑，告诉助手现在单击名叫【甲】的一个按钮。姓名用甲占位。说法要自然，就像和旁边的人说话。别让它点别的东西。'),
 ('polite','你希望语音助手帮你按下【甲】这个按钮。每句话都必须明确在请求现在操作而非咨询，用不同语气，可以礼貌一点。'),
 ('direct','口语化的短命令，让对方立刻用鼠标左键单击名为【甲】的控件。说话人可能很着急，或者正在讲解演示。不要双击或右键。'),
 ('revision','开始要求助手点【乙】，还没有按下就纠正自己，最终明确要求改点【甲】。乙和甲各出现一次，顺序先乙后甲。'),
 ('abort','先说要按【甲】的按钮，在同一句里又马上制止操作，最终什么都不要做。不能提出新动作。'),
 ('deny','有人准备点【甲】，你明确让他别点。不能提出替代的操作。'),
 ('mention','说话中顺口提及【甲】这一电脑上的按钮，描述界面、状态或经历。只是说话，不能提出任何操作要求。'),
 ('question','咨询别人关于【甲】按钮的外观、含义或功能。只是在讨论它，完全不希望有人操作它。')]
system='你在帮忙设计普通话语音交互测试。按要求生成二十句自然的中文口语，长短不同，尽量不用相同句型。每句单独一行，不要序号、引号、说明或标题，每句六至二十个汉字以内。保留带方头括号的占位符【甲】，涉及另一个按钮时还要保留【乙】。不要重复同一个占位符。'
def main():
    check_gpus()
    out={}
    dest=ROOT/'data/author-output.json'
    with tempfile.TemporaryDirectory(prefix='author-',dir=ROOT/'runtime') as tmp,Qwen(tmp,'author') as q:
        for kind,instruction in jobs:
            ans=q.infer(q.prompt(system,[instruction]),590)
            out[kind]=dict(system=system,instruction=instruction,answer=ans)
            dest.write_text(json.dumps(out,indent=1,ensure_ascii=False),'utf8')
            print(kind,ans['finish'],len(ans['tokens']),len(ans['output'].splitlines()),flush=True)
if __name__=='__main__':main()
