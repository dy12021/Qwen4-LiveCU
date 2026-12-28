"""Test the generated static page at the actual file:// URL in a disposable headless browser."""
from pathlib import Path
import sys,json
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
pre='--preview' in sys.argv
suffix='-preview' if pre else ''
url=(root/f'report{suffix}.html').as_uri()
def main():
    with sync_playwright() as p:
        b=p.chromium.launch(headless=True,args=['--disable-gpu','--disable-background-networking'])
        errors=[]
        for width,height in ((1360,950),(1024,768),(390,844)):
            page=b.new_page(viewport=dict(width=width,height=height),locale='zh-CN')
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('request',lambda r:errors.append(r.url) if not r.url.startswith(('file:','data:')) else None)
            page.goto(url)
            page.wait_for_function('document.querySelector("#image").naturalWidth > 0')
            assert page.locator('#trial option').count()==180
            assert page.locator('#bars rect').count()==180
            assert page.locator('#overlay rect').count()==1
            print('opened',width,page.locator('.metric .big').all_text_contents(),flush=True)
            page.screenshot(path=root/'results'/f'viewer{suffix}-{width}.png',full_page=True)
            for tab in ['view','watch','voice','stop']+([] if pre else ['long']):
                page.locator(f'button[data-tab="{tab}"]').click()
                page.wait_for_function('!document.querySelector("#photo").offsetWidth || document.querySelector("#image").complete')
                assert page.locator('#trial option').count()>1
                page.locator('#next').click()
                assert page.locator('#trial').input_value()=='1'
                page.keyboard.press('ArrowLeft')
                assert page.locator('#trial').input_value()=='0'
                page.locator('#failed').click()
                assert page.locator('#nothing').is_visible() or page.locator('#trial option').count()>0
                page.locator('#failed').click()
                page.locator('#filter').select_option(index=1)
                assert page.locator('#trial option').count()
                scroll=page.evaluate('document.documentElement.scrollWidth - window.innerWidth')
                assert scroll<=1,(tab,width,scroll)
            page.locator('button[data-tab=voice]').click()
            page.locator('#filter').select_option('real-mandarin')
            assert page.locator('#trial option').count()==12
            page.locator('details summary').first.click()
            assert page.locator('.trow').count()
            if width==1360:page.screenshot(path=root/'results'/f'viewer{suffix}-trace.png',full_page=True)
            page.locator('button[data-tab=watch]').click()
            page.locator('button[data-which=before]').click()
            page.wait_for_function('document.querySelector("#image").complete')
            assert page.locator('#overlay rect').count()==0
            page.locator('button[data-which=screen]').click()
            page.wait_for_function('document.querySelector("#overlay rect")!=null')
            page.locator('#graph').click(position={'x':28,'y':32})
            page.close()
        b.close()
        if errors:raise RuntimeError(errors)
        print('all tabs, shot overlays, filters, responsive widths and offline requests verified')
if __name__=='__main__':main()
