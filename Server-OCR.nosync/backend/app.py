# app.py
from flask import Flask, request, jsonify
import tensorflow as tf
import os
from tensorflow.keras.layers import Input
import tensorflow.keras.backend as K
from keras.models import load_model
from tensorflow.keras.models import Model
from tensorflow.keras.utils import img_to_array
from flask_cors import CORS

import numpy as np 
import cv2

app = Flask(__name__)
CORS(app)
def load_img(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (128,32))
    img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)[1]
    img = cv2.bitwise_not(img)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(img.shape)
    return img

arabic_letters = {'0A': '0', '1A': '1','2A': '2','6A': '6',
    '7A': '7','8A': '8','9A': '9','hhA': 'ء','amA': 'آ','aeA': 'أ',
    'ahA': 'إ','aeElaB': 'أـلـ','ahElaB': 'إـلـ','alM': 'ئـ','aaA': 'ا','aaE': 'ـا','aaElaB': 'ـاـلـ',
    'aaElaM': 'ـاـلـ','baA': 'ب','baB': 'بـ','baE': 'ـب','baM': 'ـبـ','teA': 'ة','taA': 'ت','taB': 'تـ','teE': 'ـة','taE': 'ـت',
    'taM': 'ـتـ','thA': 'ث','thB': 'ثـ','thM': 'ـثـ','jaA': 'ج','jaB': 'جـ','jaE': 'ـج','jaM': 'ـجـ',
    'jaMlaB': 'ـجـلـ','haA': 'ح','haB': 'حـ','haE': 'ـح','haM': 'ـحـ','haMlaB': 'ـحـلـ','haMmaMlaB': 'ـحـمـلـ',
    'haMnaB': 'ـحـنـ','khA': 'خ','khB': 'خـ','khE': 'ـخ','khM': 'ـخـ','khMlaB': 'ـخـلـ',
    'daA': 'د','daE': 'ـد','dhA': 'ذ','dhE': 'ـذ','raA': 'ر','raE': 'ـر','zaA': 'ز','zaE': 'ـز','seA': 'س','seB': 'سـ',
    'seE': 'ـس','seM': 'ـسـ','shA': 'ش','shB': 'شـ','shE': 'ـش','shM': 'ـشـ','saA': 'ص','saB': 'صـ','saE': 'ـص','saM': 'ـصـ',
    'deA': 'ض', 'deB': 'ضـ', 'deE': 'ـض', 'deM': 'ـضـ', 'toA': 'ط', 'toB': 'طـ', 'toE': 'ـط', 'toM': 'ـطـ','zaB': 'ظـ',
    'zaM': 'ـظـ','ayA': 'ع','ayB': 'عـ','ayE': 'ـع','ayM': 'ـعـ','ghB': 'غـ','ghM': 'ـغـ','faA': 'ف',
    'faB': 'فـ', 'faE': 'ـف', 'faM': 'ـفـ',  'jaM1laB' : 'ـجـلـ',
    'khM1laB' : 'ـخـلـ','aaE1laM' : 'ـاـلـ','kaA': 'ق','kaB': 'قـ','kaE': 'ـق','kaM': 'ـقـ',
    'keB': 'كـ', 'keE': 'ـك', 'keM': 'ـكـ', 'laA': 'ل', 'laB': 'لـ', 'laE': 'ـل',
    'laM': 'ـلـ', 'maA': 'م', 'maB': 'مـ', 'maE': 'ـم', 'maM': 'ـمـ', 'maMlaB': 'ـمـلـ',
    'naA': 'ن', 'naB': 'نـ',  'naE': 'ـن',  'naM': 'ـنـ',  'heA': 'ه',  'heB': 'هـ',
    'heE': 'ـه','heM': 'ـهـ','waA': 'و','waE': 'ـو', 'eeA': 'ى',
    'yaA': 'ي', 'yaB': 'يـ', 'eeE': 'ـى', 'yaE': 'ـي', 'yaM': 'ـيـ'
}
codes_to_chars = {
    0: 'keE', 1: 'seB', 2: 'aeA', 3: 'faB', 4: 'raE', 5: 'baM', 6: 'khMlaB', 7: '6A', 8: 'deA', 9: 'aeElaB',
    10: 'faE', 11: '1A', 12: 'zaE', 13: 'heE', 14: 'taM', 15: 'jaMlaB', 16: 'shB', 17: 'laA', 18: 'khM',
    19: 'taE', 20: 'hhA', 21: 'dhE', 22: 'kaE', 23: 'heB', 24: 'khA', 25: 'laE', 26: 'kaB', 27: 'deE',
    28: 'faM', 29: 'haMlaB', 30: 'ahElaB', 31: 'kaA', 32: 'keB', 33: 'naB', 34: 'haE', 35: 'baB', 36: 'baA',
    37: 'laM', 38: 'shM', 39: 'thA', 40: 'heA', 41: 'thB', 42: 'deM', 43: '7A', 44: 'daA', 45: 'naE', 46: '8A',
    47: '9A', 48: 'seE', 49: '0A', 50: 'keM', 51: 'haMmaMlaB', 52: 'ghM', 53: 'zaB', 54: 'saM', 55: 'maMlaB',
    56: 'yaA', 57: 'saA', 58: 'baE', 59: 'heM', 60: 'haMnaB', 61: 'ayE', 62: 'haA', 63: 'eeE', 64: 'raA',
    65: 'ayA', 66: 'dhA', 67: 'taB', 68: 'thM', 69: 'deB', 70: 'alM', 71: 'haM', 72: 'naM', 73: 'seM',
    74: 'yaE', 75: 'ahA', 76: 'toA', 77: 'khB', 78: 'naA', 79: 'saB', 80: 'amA', 81: 'shE', 82: 'eeA',
    83: 'kaM', 84: 'jaE', 85: 'laB', 86: 'daE', 87: 'zaM', 88: 'haB', 89: 'maE', 90: 'ayB', 91: 'khE',
    92: 'teA', 93: 'maA', 94: 'seA', 95: 'shA', 96: 'toE', 97: 'jaA', 98: 'zaA', 99: 'waA', 100: '2A',
    101: 'waE', 102: 'ayM', 103: 'toM', 104: 'ghB', 105: 'maM', 106: 'aaElaM', 107: 'saE', 108: 'toB',
    109: 'yaB', 110: 'teE', 111: 'jaB', 112: 'faA', 113: 'taA', 114: 'maB', 115: 'aaE', 116: 'aaElaB',
    117: 'jaM', 118: 'aaA', 119: 'yaM', 120: '-'
}

def decode_to_arabic(pred_list ,dict_):
    word_ar = []
    for char in pred_list:
        word_ar.append(dict_[char])
    return "".join(word_ar)

def ctc_loss_lambda_func(args):
    y_pred, labels, input_length, label_length = args
    y_pred = y_pred[:, 2:, :]
    return K.ctc_batch_cost(labels, y_pred , input_length, label_length)

model_Test = load_model("model/OCR_M9.keras", custom_objects={'ctc_loss_lambda_func': ctc_loss_lambda_func}, safe_mode=False)

input_data = Input(name='the_input', shape=(32, 128), dtype='float32')
y_pred = model_Test.get_layer('softmax').output

inference_model = Model(inputs=model_Test.input[0], outputs=y_pred)

# decode 
def decode_prediction_BS(pred, chars, beam_width=10):
    #pred = np.expand_dims(pred, axis=0)
    input_len = np.ones(pred.shape[0]) * (pred.shape[1] - 2)
    pred = pred[:, 2:, :]
    decoded = K.ctc_decode(pred, 
                           input_length=input_len, 
                           greedy=False, 
                           beam_width=beam_width)[0][0]

    decoded_texts = []
    for d in decoded:
        decoded_texts.append([chars[char] for char in d.numpy() if char != -1])
    return decoded_texts


UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image_file = request.files['image']
    filepath = os.path.join(UPLOAD_FOLDER, image_file.filename)
    image_file.save(filepath)

    try:
        img = load_img(filepath)
        img = img_to_array(img) 
        print(img.shape)
        pred = inference_model.predict(np.expand_dims(img, axis=0))
        decoded_texts = decode_prediction_BS(pred, codes_to_chars)
        print(decoded_texts)

        arabic_texts = decode_to_arabic(decoded_texts[0], arabic_letters)
        print(arabic_texts)

        return jsonify({"prediction": arabic_texts})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        os.remove(filepath)

if __name__ == '__main__':
    app.run(debug=True)