import os
import sys
import pandas as pd
import pytesseract
from PIL import Image
import cv2
import numpy as np
from pdf2image import convert_from_path
import PyPDF2
import re
from typing import List, Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PDFOCRExtractor:
    def __init__(self, poppler_path: str = None):
        self.poppler_path = poppler_path
        self.extracted_data = []
        if os.name == 'nt':
            pass
    
    def extract_text_with_pypdf2(self, pdf_path: str) -> List[Dict]:
        logger.info(f"Extracting text from {pdf_path} using PyPDF2...")
        extracted_data = []
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                total_pages = len(pdf_reader.pages)
                for page_num in range(total_pages):
                    try:
                        page = pdf_reader.pages[page_num]
                        text = page.extract_text()
                        if text.strip():
                            extracted_data.append({
                                'pdf_file': os.path.basename(pdf_path),
                                'page_number': page_num + 1,
                                'extraction_method': 'PyPDF2',
                                'text_content': text.strip(),
                                'text_length': len(text.strip()),
                                'has_content': True
                            })
                        else:
                            extracted_data.append({
                                'pdf_file': os.path.basename(pdf_path),
                                'page_number': page_num + 1,
                                'extraction_method': 'PyPDF2',
                                'text_content': '',
                                'text_length': 0,
                                'has_content': False
                            })
                        if (page_num + 1) % 50 == 0:
                            logger.info(f"Processed {page_num + 1}/{total_pages} pages")
                    except Exception as e:
                        logger.warning(f"Error processing page {page_num + 1}: {str(e)}")
                        extracted_data.append({
                            'pdf_file': os.path.basename(pdf_path),
                            'page_number': page_num + 1,
                            'extraction_method': 'PyPDF2',
                            'text_content': '',
                            'text_length': 0,
                            'has_content': False,
                            'error': str(e)
                        })
        except Exception as e:
            logger.error(f"Error reading PDF {pdf_path}: {str(e)}")
        return extracted_data
    
    def extract_text_with_ocr(self, pdf_path: str, dpi: int = 300) -> List[Dict]:
        logger.info(f"Extracting text from {pdf_path} using OCR...")
        extracted_data = []
        try:
            if self.poppler_path:
                images = convert_from_path(pdf_path, dpi=dpi, poppler_path=self.poppler_path)
            else:
                images = convert_from_path(pdf_path, dpi=dpi)
            total_pages = len(images)
            logger.info(f"Converted {total_pages} pages to images")
            for page_num, image in enumerate(images):
                try:
                    opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                    processed_image = self._preprocess_image(opencv_image)
                    text = pytesseract.image_to_string(processed_image, config='--psm 6')
                    if text.strip():
                        extracted_data.append({
                            'pdf_file': os.path.basename(pdf_path),
                            'page_number': page_num + 1,
                            'extraction_method': 'OCR',
                            'text_content': text.strip(),
                            'text_length': len(text.strip()),
                            'has_content': True
                        })
                    else:
                        extracted_data.append({
                            'pdf_file': os.path.basename(pdf_path),
                            'page_number': page_num + 1,
                            'extraction_method': 'OCR',
                            'text_content': '',
                            'text_length': 0,
                            'has_content': False
                        })
                    if (page_num + 1) % 10 == 0:
                        logger.info(f"OCR processed {page_num + 1}/{total_pages} pages")
                except Exception as e:
                    logger.warning(f"Error processing page {page_num + 1} with OCR: {str(e)}")
                    extracted_data.append({
                        'pdf_file': os.path.basename(pdf_path),
                        'page_number': page_num + 1,
                        'extraction_method': 'OCR',
                        'text_content': '',
                        'text_length': 0,
                        'has_content': False,
                        'error': str(e)
                    })
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path} with OCR: {str(e)}")
        return extracted_data
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((1, 1), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return binary
    
    def extract_from_pdf(self, pdf_path: str, use_ocr: bool = False, dpi: int = 300) -> List[Dict]:
        if not os.path.exists(pdf_path):
            logger.error(f"PDF file not found: {pdf_path}")
            return []
        if use_ocr:
            return self.extract_text_with_ocr(pdf_path, dpi)
        else:
            return self.extract_text_with_pypdf2(pdf_path)
    
    def process_multiple_pdfs(self, pdf_paths: List[str], use_ocr: bool = False, dpi: int = 300) -> List[Dict]:
        all_extracted_data = []
        for pdf_path in pdf_paths:
            logger.info(f"Processing: {pdf_path}")
            extracted_data = self.extract_from_pdf(pdf_path, use_ocr, dpi)
            all_extracted_data.extend(extracted_data)
        return all_extracted_data
    
    def save_to_csv(self, data: List[Dict], output_path: str):
        try:
            df = pd.DataFrame(data)
            df.to_csv(output_path, index=False, encoding='utf-8')
            logger.info(f"Data saved to {output_path}")
            logger.info(f"Total rows: {len(df)}")
            logger.info(f"Columns: {list(df.columns)}")
            if not df.empty:
                logger.info(f"Pages with content: {df['has_content'].sum()}")
                logger.info(f"Pages without content: {(~df['has_content']).sum()}")
                logger.info(f"Average text length: {df['text_length'].mean():.2f}")
        except Exception as e:
            logger.error(f"Error saving to CSV: {str(e)}")
    
    def analyze_content(self, data: List[Dict]) -> Dict:
        if not data:
            return {}
        df = pd.DataFrame(data)
        analysis = {
            'total_pages': len(df),
            'pages_with_content': df['has_content'].sum(),
            'pages_without_content': (~df['has_content']).sum(),
            'total_text_length': df['text_length'].sum(),
            'average_text_length': df['text_length'].mean(),
            'max_text_length': df['text_length'].max(),
            'min_text_length': df['text_length'].min(),
            'extraction_methods': df['extraction_method'].value_counts().to_dict(),
            'pdf_files': df['pdf_file'].unique().tolist()
        }
        return analysis

def main():
    pdf_files = [f for f in os.listdir('.') if f.lower().endswith('.pdf')]
    if not pdf_files:
        logger.error("No PDF files found in current directory")
        return
    logger.info(f"Found PDF files: {pdf_files}")
    extractor = PDFOCRExtractor()
    logger.info("Starting text extraction with PyPDF2...")
    extracted_data = extractor.process_multiple_pdfs(pdf_files, use_ocr=False)
    content_pages = [d for d in extracted_data if d['has_content']]
    logger.info(f"PyPDF2 extracted content from {len(content_pages)} pages")
    if len(content_pages) < len(extracted_data) * 0.3:  
        logger.info("PyPDF2 didn't extract sufficient content, trying OCR...")
        logger.info("Note: OCR will take significantly longer but should be more comprehensive")
        response = input("Do you want to proceed with OCR? This will take much longer. (y/n): ")
        if response.lower() == 'y':
            extracted_data = extractor.process_multiple_pdfs(pdf_files, use_ocr=True, dpi=300)
    output_file = "extracted_text_dataset.csv"
    extractor.save_to_csv(extracted_data, output_file)
    analysis = extractor.analyze_content(extracted_data)
    logger.info("Content Analysis:")
    for key, value in analysis.items():
        logger.info(f"  {key}: {value}")
    logger.info(f"Text extraction complete! Results saved to {output_file}")

if __name__ == "__main__":
    main()
