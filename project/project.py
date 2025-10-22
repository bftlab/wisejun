import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import numpy as np
import cv2
from ultralytics import YOLO
import os

# ===========================
# 1. YOLO 모델 불러오기
# ===========================
yolo_model = YOLO("yolov8n.pt")  # yolov8n.pt 필요시 다운로드

# ===========================
# 2. 한글 경로 지원 이미지 로드
# ===========================
def imread_unicode(path):
    """한글 경로 이미지 불러오기"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

# ===========================
# 3. BBox 보정
# ===========================
def clamp_bbox(bbox, img):
    """bbox 좌표가 이미지 밖으로 나가지 않게 보정"""
    x1, y1, x2, y2 = bbox
    h, w = img.shape[:2]
    x1 = max(0, min(int(x1), w - 1))
    x2 = max(0, min(int(x2), w))
    y1 = max(0, min(int(y1), h - 1))
    y2 = max(0, min(int(y2), h))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)

# ===========================
# 4. BBox 중앙 축소
# ===========================
def shrink_bbox(bbox, scale=0.5):
    """bbox를 중앙 기준으로 축소"""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    dw, dh = int(w * (1 - scale) / 2), int(h * (1 - scale) / 2)
    return (x1 + dw, y1 + dh, x2 - dw, y2 - dh)

# ===========================
# 5. K-Means 기반 대표 색상 추출 (GrabCut 전경 사용)
# ===========================
def extract_dominant_color_grabcut_kmeans(img, bbox=None, grabcut_iter=3, k=3):
    """
    GrabCut으로 전경 분리 후 K-Means로 대표색 추출
    :param img: BGR 이미지
    :param bbox: (x1,y1,x2,y2) 전경 영역
    :param grabcut_iter: GrabCut 반복 횟수
    :param k: K-Means 클러스터 수
    :return: (R,G,B) 튜플 대표색
    """
    if img is None:
        return None

    h, w = img.shape[:2]

    # bbox 없으면 중앙 50% 사용
    if bbox is None:
        bbox = clamp_bbox(shrink_bbox((0,0,w,h), scale=0.5), img)
    else:
        bbox = clamp_bbox(bbox, img)

    if bbox is None:
        return None

    x1, y1, x2, y2 = bbox

    # --- GrabCut ---
    mask = np.zeros(img.shape[:2], np.uint8)
    bgdModel = np.zeros((1,65), np.float64)
    fgdModel = np.zeros((1,65), np.float64)
    rect = (x1, y1, x2-x1, y2-y1)

    try:
        cv2.grabCut(img, mask, rect, bgdModel, fgdModel, grabcut_iter, mode=cv2.GC_INIT_WITH_RECT)
    except Exception:
        mask[y1:y2, x1:x2] = 3  # 강제 전경 fallback

    # 전경 픽셀 선택
    fg_mask = np.where((mask==1)|(mask==3),1,0).astype('uint8')
    roi_fg_pixels = img[y1:y2, x1:x2][fg_mask[y1:y2, x1:x2]==1]

    if len(roi_fg_pixels) == 0:
        roi_fg_pixels = img[y1:y2, x1:x2].reshape(-1,3)

    # BGR -> RGB
    pixels = cv2.cvtColor(roi_fg_pixels.reshape(-1,1,3), cv2.COLOR_BGR2RGB).reshape(-1,3).astype(np.float32)

    # --- K-Means ---
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    try:
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    except Exception:
        return None

    # 가장 많은 픽셀 군집 선택
    _, counts = np.unique(labels, return_counts=True)
    dominant = centers[np.argmax(counts)]
    return tuple(map(int, dominant))

# ===========================
# 6. 모프 데이터
# ===========================
morphs = {
    "Axanthic": "열성",
    "Lilly White": "우성",
    "Patternless": "다인자",
    "Bicolor": "다인자",
    "Flame": "다인자",
    "Harlequin": "다인자",
    "Extreme Harlequin": "다인자",
    "Tiger": "다인자",
    "Brindle": "다인자",
    "Dalmatian": "다인자",
    "Pinstripe": "다인자",
    "Sable": "우성",
    "Cappuccino": "다인자",
    "Frappuccino": "다인자"
}
MORPH_IMG_DIR = "morph_images"

# ===========================
# 7. GUI 클래스
# ===========================
class GeckoBreedingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("크레스티드 게코 교배 모프 예측기 (K-Means)")
        self.male_img = None
        self.female_img = None
        self.male_color = None
        self.female_color = None
        self.build_ui()

    # ---------------------------
    # UI 구성
    # ---------------------------
    def build_ui(self):
        frame_parents = tk.Frame(self.root)
        frame_parents.pack(pady=10)

        # 수컷
        left_col = tk.Frame(frame_parents)
        left_col.grid(row=0, column=0, padx=10)
        self.male_canvas = tk.Canvas(left_col, width=200, height=200, bg="lightgray")
        self.male_canvas.pack()
        tk.Button(left_col, text="수컷 이미지 업로드", command=self.load_male_image).pack(pady=4)
        tk.Button(left_col, text="수컷 색 추출 (K-Means)", command=lambda: self.extract_color("male")).pack(pady=4)
        self.male_color_label = tk.Label(left_col, text="수컷 대표색 없음", width=20)
        self.male_color_label.pack(pady=4)

        # 암컷
        right_col = tk.Frame(frame_parents)
        right_col.grid(row=0, column=1, padx=10)
        self.female_canvas = tk.Canvas(right_col, width=200, height=200, bg="lightgray")
        self.female_canvas.pack()
        tk.Button(right_col, text="암컷 이미지 업로드", command=self.load_female_image).pack(pady=4)
        tk.Button(right_col, text="암컷 색 추출 (K-Means)", command=lambda: self.extract_color("female")).pack(pady=4)
        self.female_color_label = tk.Label(right_col, text="암컷 대표색 없음", width=20)
        self.female_color_label.pack(pady=4)

        # 모프 선택 + 기여도
        frame_morphs = tk.LabelFrame(self.root, text="모프 선택 및 기여도(%)")
        frame_morphs.pack(pady=10, padx=6, fill="x")

        tk.Label(frame_morphs, text="수컷 모프").grid(row=0, column=0, padx=5, pady=5, sticky="e")
        self.male_morph = ttk.Combobox(frame_morphs, values=self.get_morph_options(), state="readonly", width=25)
        self.male_morph.grid(row=0, column=1, padx=5, pady=5)
        self.male_morph.bind("<<ComboboxSelected>>", self.update_polygenic_inputs)
        self.male_spin = tk.Spinbox(frame_morphs, from_=0, to=100, width=6)
        self.male_spin.grid(row=0, column=2, padx=5, pady=5)
        self.male_spin.delete(0,"end"); self.male_spin.insert(0,"50")

        tk.Label(frame_morphs, text="암컷 모프").grid(row=1, column=0, padx=5, pady=5, sticky="e")
        self.female_morph = ttk.Combobox(frame_morphs, values=self.get_morph_options(), state="readonly", width=25)
        self.female_morph.grid(row=1, column=1, padx=5, pady=5)
        self.female_morph.bind("<<ComboboxSelected>>", self.update_polygenic_inputs)
        self.female_spin = tk.Spinbox(frame_morphs, from_=0, to=100, width=6)
        self.female_spin.grid(row=1, column=2, padx=5, pady=5)
        self.female_spin.delete(0,"end"); self.female_spin.insert(0,"50")

        self.male_spin.config(state="disabled")
        self.female_spin.config(state="disabled")

        # 예측 버튼 + 결과
        tk.Button(self.root, text="자식 모프 예측", command=self.predict_morph).pack(pady=10)
        self.result_label = tk.Label(self.root, text="예측 결과가 여기에 표시됩니다.", font=("맑은 고딕",12))
        self.result_label.pack(pady=5)
        self.child_img_label = tk.Label(self.root)
        self.child_img_label.pack(pady=5)

    # ---------------------------
    # 모프 옵션
    # ---------------------------
    def get_morph_options(self):
        return [f"{name} ({info})" for name, info in morphs.items()]

    def parse_morph(self, text):
        name = text.split(" (")[0]
        return name, morphs[name]

    # ---------------------------
    # 이미지 업로드
    # ---------------------------
    def load_male_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files","*.png *.jpg *.jpeg")])
        if path:
            img = imread_unicode(path)
            self.male_img = img
            self.show_image_on_canvas(img, self.male_canvas)

    def load_female_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files","*.png *.jpg *.jpeg")])
        if path:
            img = imread_unicode(path)
            self.female_img = img
            self.show_image_on_canvas(img, self.female_canvas)

    def show_image_on_canvas(self, img, canvas):
        canvas.delete("all")
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        pil.thumbnail((200,200))
        tk_img = ImageTk.PhotoImage(pil)
        canvas.image = tk_img
        canvas.create_image(100,100,anchor="center",image=tk_img)

    # ---------------------------
    # 색 추출 (K-Means)
    # ---------------------------
    def extract_color(self, parent):
        img = self.male_img if parent=="male" else self.female_img
        canvas = self.male_canvas if parent=="male" else self.female_canvas
        if img is None:
            messagebox.showwarning("경고","먼저 이미지를 업로드하세요.")
            return

        # YOLO 예측
        results = yolo_model.predict(img, imgsz=640, verbose=False)
        bbox = None
        draw_img = img.copy()
        if results and len(results)>0 and len(results[0].boxes.xyxy)>0:
            boxes_np = results[0].boxes.xyxy.cpu().numpy().astype(int)
            areas = (boxes_np[:,2]-boxes_np[:,0])*(boxes_np[:,3]-boxes_np[:,1])
            best_idx = int(np.argmax(areas))
            x1,y1,x2,y2 = boxes_np[best_idx]
            bbox = clamp_bbox((x1,y1,x2,y2), img)
            if bbox:
                cv2.rectangle(draw_img,(bbox[0],bbox[1]),(bbox[2],bbox[3]),(200,200,0),2)
        else:
            h,w = img.shape[:2]
            bbox = clamp_bbox(shrink_bbox((0,0,w,h),scale=0.5),img)
            if bbox:
                cv2.rectangle(draw_img,(bbox[0],bbox[1]),(bbox[2],bbox[3]),(200,200,0),2)

        # K-Means 대표색 추출
        color = extract_dominant_color_grabcut_kmeans(img,bbox=bbox,k=3)

        # Canvas 업데이트
        canvas.delete("all")
        pil = Image.fromarray(cv2.cvtColor(draw_img, cv2.COLOR_BGR2RGB))
        pil.thumbnail((200,200))
        tk_img = ImageTk.PhotoImage(pil)
        canvas.image = tk_img
        canvas.create_image(100,100,anchor="center",image=tk_img)

        # 색 레이블 업데이트
        if color:
            if parent=="male":
                self.male_color = color
                self.update_color_label(color,self.male_color_label)
            else:
                self.female_color = color
                self.update_color_label(color,self.female_color_label)
        else:
            messagebox.showwarning("경고","대표색을 추출할 수 없습니다.")

    def update_color_label(self,color,label):
        r,g,b = color
        hex_color = f"#{r:02x}{g:02x}{b:02x}"
        label.config(text=f"RGB: ({r},{g},{b})", bg=hex_color, fg="white")

    # ---------------------------
    # 기여도 활성화
    # ---------------------------
    def update_polygenic_inputs(self,event=None):
        male_name,male_inherit = self.parse_morph(self.male_morph.get()) if self.male_morph.get() else ("","")
        female_name,female_inherit = self.parse_morph(self.female_morph.get()) if self.female_morph.get() else ("","")
        if male_inherit=="다인자" or female_inherit=="다인자":
            self.male_spin.config(state="normal")
            self.female_spin.config(state="normal")
        else:
            self.male_spin.config(state="disabled")
            self.female_spin.config(state="disabled")

    # ---------------------------
    # 모프 예측
    # ---------------------------
    def predict_morph(self):
        if not self.male_morph.get() or not self.female_morph.get():
            messagebox.showwarning("경고","부모 모프를 모두 선택하세요.")
            return
        male_name,male_inherit = self.parse_morph(self.male_morph.get())
        female_name,female_inherit = self.parse_morph(self.female_morph.get())
        child_img = None
        # 우성/열성 규칙
        if male_inherit=="우성" and female_inherit=="열성":
            result = f"자식은 {male_name} 모프 확률 높음 (우성)"
            child_img = self.load_child_image(male_name)
        elif female_inherit=="우성" and male_inherit=="열성":
            result = f"자식은 {female_name} 모프 확률 높음 (우성)"
            child_img = self.load_child_image(female_name)
        elif male_inherit=="열성" and female_inherit=="열성":
            result = f"자식은 {male_name} 모프 표현 가능 (열성 동형접합)"
            child_img = self.load_child_image(male_name)
        else:
            # 다인자
            try: m_rate = int(self.male_spin.get())
            except: m_rate=0
            try: f_rate = int(self.female_spin.get())
            except: f_rate=0
            if m_rate>f_rate:
                main = male_name
                child_img = self.load_child_image(main)
                result = f"자식은 {main} 모프 중심 ({male_name} {m_rate}% + {female_name} {f_rate}%)"
            elif f_rate>m_rate:
                main = female_name
                child_img = self.load_child_image(main)
                result = f"자식은 {main} 모프 중심 ({male_name} {m_rate}% + {female_name} {f_rate}%)"
            else:
                result = f"자식은 {male_name}·{female_name} 혼합 모프 ({male_name} {m_rate}% + {female_name} {f_rate}%)"
                child_img = None
        self.result_label.config(text=result)
        # 자식 이미지 표시
        if child_img:
            tk_img = ImageTk.PhotoImage(child_img)
            self.child_img_label.config(image=tk_img,text="")
            self.child_img_label.image=tk_img
        else:
            self.child_img_label.config(image="",text="자식 모프 이미지 없음")

    def load_child_image(self,morph_name):
        path = os.path.join(MORPH_IMG_DIR,f"{morph_name}.jpg")
        if os.path.exists(path):
            img = Image.open(path).convert("RGB")
            img.thumbnail((200,200))
            return img
        return None

# ===========================
# 8. 실행
# ===========================
if __name__=="__main__":
    root = tk.Tk()
    app = GeckoBreedingApp(root)
    root.mainloop()
