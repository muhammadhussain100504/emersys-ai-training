import cv2

# # Image load karein aur Grayscale mein convert karein
# img = cv2.imread("image.png")
# gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# # Threshold apply karein taake object background se alag ho jaye
# _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# # Contours find karein
# contours, hierarchy = cv2.findContours(
#     thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
# )

# print(f"Total contours milay: {len(contours)}")

# # Original image par contours draw karein (-1 ka matlab sab contours draw honge, Green color (0,255,0), thickness = 2)
# cv2.drawContours(img, contours, -1, (0, 255, 0), 2)

# cv2.imshow("Contours", img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

import cv2

# Webcam open karein (0 for default webcam)
cap = cv2.VideoCapture(0)

# Check karein ke webcam khula ya nahi
if not cap.isOpened():
  print("Webcam nahi khul saka!")
  exit()

while True:
  # Frame by frame read karein
  ret, frame = cap.read()

  if not ret:
    print("Frame nahi mil raha.")
    break

  # Frame par ek rectangle aur text annotate karein (Live processing)
  cv2.rectangle(frame, (100, 100), (400, 400), (0, 255, 255), 2)
  cv2.putText(
      frame,
      "Live Webcam Feed",
      (100, 90),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.8,
      (0, 255, 255),
      2,
  )

  # Live frame display karein
  cv2.imshow("Webcam Stream", frame)

  # 'q' key press karne par loop se bahar aa jayein
  if cv2.waitKey(1) & 0xFF == ord("q"):
    break

# Resources release karein
cap.release()
cv2.destroyAllWindows()