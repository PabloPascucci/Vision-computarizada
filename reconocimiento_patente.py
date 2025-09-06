import numpy as np
import cv2
from copy import deepcopy
from PIL import Image
import pytesseract as tess

def preprocess(img):
    # Esta función toma una imagen, aplica desenfoque, usa sobel para obtener líneas horizontales. Luego devuelve la imagen binarizada
    cv2.imshow("Input", img)
    cv2.waitKey(0)

    imgBlurred = cv2.GaussianBlur(img, (5, 5), 0)
    gray = cv2.cvtColor(imgBlurred, cv2.COLOR_BGR2GRAY)
    
    sobelx = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)
    cv2.imshow("Sobel", sobelx)
    cv2.waitKey(0)
    
    _, threshold_img = cv2.threshold(sobelx, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cv2.imshow("Threshold", threshold_img)
    cv2.waitKey(0)
    
    return threshold_img

def cleanPlate(plate):
    # Esta función consigue que los trazados que más probablemente se asemejen a la forma de una patente
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    tresh = cv2.dilate(gray, kernel, iterations=1)
    
    _, tresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(tresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        areas = [cv2.contourArea(c) for c in contours]
        max_index = np.argmax(areas)
        
        max_cnt = contours[max_index]
        max_cntAreas = areas[max_index]
        x, y, w, h = cv2.boundingRect(max_cnt)
        
        if not ratioCheck(max_cntAreas, w, h):
            return plate, None
        
        cleaned_final = tresh[y:y+h, x:x+w]
        cv2.imshow("Function Test", cleaned_final)
        cv2.waitKey(0)
        return cleaned_final, [x, y, w, h]
    
    else:
        return plate, None

def extract_contours(threshold_img):
    # Esta función devuelve los contornos extraídos
    element = cv2.getStructuringElement(shape=cv2.MORPH_RECT, ksize=(17, 3))
    morph_img_threshold = threshold_img.copy()
    cv2.morphologyEx(src=threshold_img, op=cv2.MORPH_CLOSE, kernel=element, dst=morph_img_threshold)
    cv2.imshow("Morphed", morph_img_threshold)
    cv2.waitKey(0)
    
    contours, _ = cv2.findContours(morph_img_threshold, mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_SIMPLE)
    return contours

def ratioCheck(area, width, height):
    # Esta función inspecciona la relación del contorno para asegurar que cumple con los requisitos adecuados a una patente real
    ratio = float(width) / float(height)
    if ratio < 1:
        ratio = 1 / ratio
    
    aspect = 4.7272
    min_area = 15 * aspect * 15  # Área mínima
    max_area = 125 * aspect * 125  # Área máxima
    
    min_ratio = 3
    max_ratio = 6
    
    if (area < min_area or area > max_area) or (ratio < min_ratio or ratio > max_ratio):
        return False
    return True

def isMaxWhite(plate):
    # Comprueba el color medio de la patente potencial y si hay más píxeles blancos que negros, devuelve True
    avg = np.mean(plate)
    if avg >= 115:
        return True
    else:
        return False

def validateRotationAndRatio(rect):
    # Comprueba el ángulo del rectángulo de la posible patente
    (x, y), (width, height), rect_angle = rect
    
    if width > height:
        angle = -rect_angle
    else:
        angle = 90 + rect_angle
    
    if angle > 15:
        return False
    
    if height == 0 or width == 0:
        return False
    
    area = height * width
    if not ratioCheck(area, width, height):
        return False
    else:
        return True

def cleanAndRead(img, contours):
    # Toma los contornos extraídos y una vez que pasa la rotación y el ratio, comprueba que pasa la matrícula potencial a PyTesseract para la lectura de OCR
    for i, cnt in enumerate(contours):
        min_rect = cv2.minAreaRect(cnt)
        
        if validateRotationAndRatio(min_rect):
            x, y, w, h = cv2.boundingRect(cnt)
            plate_img = img[y:y+h, x:x+w]
            
            if isMaxWhite(plate_img):
                clean_plate, rect = cleanPlate(plate_img)
                
                if rect:
                    x1, y1, w1, h1 = rect
                    x, y, w, h = x + x1, y + y1, w1, h1
                    cv2.imshow("Cleaned Plate", clean_plate)
                    cv2.waitKey(0)
                    
                    clean_plate = cv2.cvtColor(clean_plate, cv2.COLOR_BGR2GRAY)
                    plate_img = Image.fromarray(clean_plate)
                    text = tess.image_to_string(plate_img, lang='eng')
                    print("Texto Detectado:", text)
                    
                    img = cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.imshow("Detected Plate", img)
                    cv2.waitKey(0)

if __name__ == '__main__':
    print("DETECTANDO PLACA...")
    
    img = cv2.imread("./patente/patente.jpg")
    threshold_img = preprocess(img)
    contours = extract_contours(threshold_img)
    cleanAndRead(img, contours)
    cv2.destroyAllWindows()