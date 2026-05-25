from django.shortcuts import render
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np

import io
import base64

# モデルのロード（サーバー起動時に1回だけ実行）
# ※環境によってエラーが出る場合は関数の外に出します
model = VGG16(weights='imagenet')

def index(request):
    results = None
    img_data = None

    if request.method == 'POST' and request.FILES.get('file'):
        try:
            file = request.FILES['file']
            
            # 1. 画像ファイルをバイナリとして読み込む
            img_bytes = file.read()
            
            # 2. 判定結果と一緒に表示するためにBase64エンコード（HTML表示用）
            img_data = base64.b64encode(img_bytes).decode('utf-8')

            # 3. VGG16で判定するためにBytesIO経由で画像を開く
            img_stream = io.BytesIO(img_bytes)
            # 画像をRGB形式に強制変換（RGBAなどのエラーを防ぐ）
            img = Image.open(img_stream).convert('RGB')
            img = img.resize((224, 224))
            
            # 4. VGG16用の画像前処理
            x = img_to_array(img)
            x = np.expand_dims(x, axis=0) # 1枚の画像として次元を増やす
            x = preprocess_input(x)

            # 5. 判定実行
            preds = model.predict(x)
            results = decode_predictions(preds, top=5)[0]
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            # エラーが起きた場合は results を None のままにする

    return render(request, 'index.html', {
        'results': results,
        'img_data': img_data,
    })
