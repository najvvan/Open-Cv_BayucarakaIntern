import cv2
import numpy as np

img = cv2.imread("/home/najwan/opencv-najvvan/tugas/soal1.png")
if img is None:
    print("Gambar tidak ditemukan")
    exit()

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
out = img.copy()

# Hijau
lower_green = np.array([18, 0, 0])
upper_green = np.array([81, 255, 181])

# Kuning
lower_yellow = np.array([16, 144, 200])
upper_yellow = np.array([32, 255, 255])

# Merah (Terdapat dua range karena bagian terang dan gelap merah kontras jadi bisa tercover semuanya)
lower_red1 = np.array([0, 127, 0])
upper_red1 = np.array([4, 255, 255])

lower_red2 = np.array([0, 166, 21])
upper_red2 = np.array([8, 255, 255])

# Oren
lower_orange = np.array([0, 219, 170])
upper_orange = np.array([17, 255, 255])

mask_green = cv2.inRange(hsv, lower_green, upper_green)
contours_green, _ = cv2.findContours(mask_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

for cnt in contours_green:
    #Mengabaikan area contour yang kecil
    if cv2.contourArea(cnt) < 20000:
        continue
    x, y, w, h = cv2.boundingRect(cnt)
    cv2.rectangle(out, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(out, "Hijau", (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

# Menghapus piksel hijau dari citra HSV agar tidak terdeteksi ulang
hsv[mask_green > 0] = (0, 0, 0)

mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
contours_yellow, _ = cv2.findContours(mask_yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

for cnt in contours_yellow:
    #Mengabaikan area contour yang kecil
    if cv2.contourArea(cnt) < 20000:
        continue
    x, y, w, h = cv2.boundingRect(cnt)
    cv2.rectangle(out, (x, y), (x+w, y+h), (0, 255, 255), 2)
    cv2.putText(out, "Kuning", (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

# Menghapus piksel kuning dari citra HSV agar tidak terdeteksi ulang
hsv[mask_yellow > 0] = (0, 0, 0)

mask_red = (
    cv2.inRange(hsv, lower_red1, upper_red1) |
    cv2.inRange(hsv, lower_red2, upper_red2)
)

contours_red, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

for cnt in contours_red:
    #Mengabaikan area contour yang kecil
    if cv2.contourArea(cnt) < 20000:
        continue
    x, y, w, h = cv2.boundingRect(cnt)
    cv2.rectangle(out, (x, y), (x+w, y+h), (0, 0, 255), 2)
    cv2.putText(out, "Merah", (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

# Menghapus piksel merah dari citra HSV agar tidak terdeteksi ulang
hsv[mask_red > 0] = (0, 0, 0)

mask_orange = cv2.inRange(hsv, lower_orange, upper_orange)
contours_orange, _ = cv2.findContours(mask_orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

for cnt in contours_orange:
    #Mengabaikan area contour yang kecil
    if cv2.contourArea(cnt) < 20000:
        continue
    x, y, w, h = cv2.boundingRect(cnt)
    cv2.rectangle(out, (x, y), (x+w, y+h), (0, 165, 255), 2)
    cv2.putText(out, "Oren", (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,165,255), 2)

cv2.imshow("Paprika", out)
cv2.waitKey(0)
cv2.destroyAllWindows()
