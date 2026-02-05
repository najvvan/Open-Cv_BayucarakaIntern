import cv2
import numpy as np

img = cv2.imread("/home/najwan/opencv-najvvan/tugas/soal2.png")
if img is None:
    raise ValueError("Gambar tidak ditemukan")

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
out = img.copy()

lower_brown = np.array([0, 190, 52])
upper_brown = np.array([179, 255, 255])

mask = cv2.inRange(hsv, lower_brown, upper_brown)

contours, _ = cv2.findContours(
    mask,
    cv2.RETR_LIST,  #Untuk mendeteksi contour baik bagian dalam maupun luar huruf          
    cv2.CHAIN_APPROX_SIMPLE
)

total_sisi = 0

for cnt in contours:
    #Mengabaikan noise 
    if cv2.contourArea(cnt) < 500:
        continue
    
    #Menghitung keliling contour
    peri = cv2.arcLength(cnt, True)

    #Menghiolangkan titik titik contour yang segaris dan menyisakan 
    #titik contour yang mengalami perubahan siginifikan, dengan kata lain titik sudut
    approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

    total_sisi += len(approx)

cv2.putText(
    out,
    f"{total_sisi}",
    (10, 110),
    cv2.FONT_HERSHEY_SIMPLEX,
    5,
    (0, 0, 255),
    5
)

cv2.imshow("Hitung Sisi dengan Masking", out)
cv2.waitKey(0)
cv2.destroyAllWindows()
