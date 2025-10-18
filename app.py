from flask import Flask, render_template, Response, request, jsonify
from camera import VideoCamera
import random

app = Flask(__name__)
camera = VideoCamera()
pothole_coords = []

@app.route('/')
def index():
    return render_template('index.html')

def gen(camera):
    while True:
        frame = camera.get_frame()
        if not frame:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen(camera),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/add_pothole', methods=['POST'])
def add_pothole():
    coord = {
        "lat": round(random.uniform(12.9000, 12.9500), 6),
        "lon": round(random.uniform(77.5000, 77.6000), 6)
    }
    pothole_coords.append(coord)
    return jsonify({"status": "success", "coord": coord})

@app.route('/get_potholes')
def get_potholes():
    return jsonify(pothole_coords)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5050, debug=True)
