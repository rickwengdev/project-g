"""Extract reference features. No fitted weights or test labels are used at inference."""

from dataset import decode, images
from engine import cv_path, DATA, MODELS, Detector, cv2, np, primary, unit
from protocol import selected


class SFace:
    def __init__(self):
        self.net = cv2.FaceRecognizerSF.create(cv_path(MODELS / "sface.onnx"), "")

    def __call__(self, img, row):
        return unit(self.net.feature(self.net.alignCrop(img, row))[0])


class CaffeAge:
    def __init__(self):
        self.net = cv2.dnn.readNetFromCaffe(
            cv_path(MODELS / "age_deploy.prototxt"), cv_path(MODELS / "age_net.caffemodel")
        )

    def __call__(self, img, row):
        x, y, w, h = row[:4]
        face = img[max(0, int(y) - 20) : int(y + h) + 20, max(0, int(x) - 20) : int(x + w) + 20]
        self.net.setInput(
            cv2.dnn.blobFromImage(face, 1.0, (227, 227), (78.4263377603, 87.7689143744, 114.895847746))
        )
        return [1, 5, 10, 17.5, 28.5, 40.5, 50.5, 80][self.net.forward().argmax()]


def extract():
    ids = np.array([person for person, _, _ in images()])
    ix = selected(ids)
    print("Subjects and images", len(np.unique(ids[ix])), len(ix), flush=True)
    ref = SFace()
    yunet, yolo, scrfd = Detector("yunet", 320, 0.6), Detector("yolo", 640, 0.25), Detector("scrfd")
    caffe = CaffeAge()
    vecs = {key: np.zeros((len(ids), 128), np.float32) for key in ["yunet", "yolo"]}
    gray = np.zeros((len(ix), 112, 112), np.uint8)
    age = np.full(len(ids), np.nan)
    idx = dict(zip(ix, range(len(ix))))
    for i, (person, _, raw) in enumerate(images()):
        if i not in idx:
            continue
        img = decode(raw)
        for det in (yunet, yolo):
            row = primary(det(img), img.shape)
            if row is not None:
                vecs[det.name][i] = ref(img, row)
                if det is yunet:
                    gray[idx[i]] = cv2.cvtColor(ref.net.alignCrop(img, row), cv2.COLOR_BGR2GRAY)
        row = primary(scrfd(img), img.shape)
        if row is not None:
            age[i] = caffe(img, row)
        if idx[i] % 100 == 0:
            print(idx[i], flush=True)
    np.savez(DATA / "references.npz", **vecs, age=age, ids=ids, ix=ix, gray=gray)


if __name__ == "__main__":
    extract()
