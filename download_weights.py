import requests
import os
import sys

os.makedirs('models/weights', exist_ok=True)

model_urls = {
    'GPEN-BFR-512.pth': [
        'https://hf-mirror.com/akhaliq/GPEN/resolve/main/GPEN-BFR-512.pth',
        'https://hf-mirror.com/Serge3006/GPEN/resolve/main/GPEN-BFR-512.pth',
    ],
    'RetinaFace-R50.pth': [
        'https://hf-mirror.com/akhaliq/GPEN/resolve/main/RetinaFace-R50.pth',
        'https://hf-mirror.com/Serge3006/GPEN/resolve/main/RetinaFace-R50.pth',
    ],
    'ParseNet-latest.pth': [
        'https://hf-mirror.com/akhaliq/GPEN/resolve/main/ParseNet-latest.pth',
        'https://hf-mirror.com/Serge3006/GPEN/resolve/main/ParseNet-latest.pth',
    ],
}


def download_file(url, save_path):
    print(f'  下载: {url}')
    r = requests.get(url, stream=True, timeout=30)
    if r.status_code != 200:
        print(f'  HTTP {r.status_code}')
        return False
    total = int(r.headers.get('content-length', 0))
    downloaded = 0
    with open(save_path, 'wb') as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded * 100 // total
                    sys.stdout.write(f'\r  进度: {pct}% ({downloaded//1024//1024}MB/{total//1024//1024}MB)')
                    sys.stdout.flush()
    print()
    return downloaded > 1024 * 1024


for name, urls in model_urls.items():
    path = os.path.join('models', 'weights', name)
    if os.path.exists(path) and os.path.getsize(path) > 1024 * 1024:
        size_mb = os.path.getsize(path) / 1024 / 1024
        print(f'[已存在] {name} ({size_mb:.1f} MB)')
        continue
    print(f'\n[下载] {name}')
    success = False
    for url in urls:
        try:
            if download_file(url, path):
                size_mb = os.path.getsize(path) / 1024 / 1024
                print(f'  成功! {size_mb:.1f} MB')
                success = True
                break
            else:
                print('  文件太小，尝试下一个源...')
        except Exception as e:
            print(f'  失败: {e}')
    if not success:
        print(f'  [警告] {name} 下载失败，请手动下载')

print('\n=== 完成 ===')
print('已存在的模型:')
for f in os.listdir('models/weights'):
    p = os.path.join('models', 'weights', f)
    print(f'  {f}: {os.path.getsize(p)/1024/1024:.1f} MB')
