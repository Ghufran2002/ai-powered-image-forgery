import datetime
from django.shortcuts import render, redirect, HttpResponseRedirect
import asyncio
from multiprocessing import Pool
import numpy as np
import subprocess

# import streamlit as st
import sys
import os
from website.ImageForgeryDetection.FakeImageDetector import FID
##from website.videoForgeryDetection.videoFunctions import *
from django.core.files.storage import FileSystemStorage

import website.ImageForgeryDetection.double_jpeg_compression as djc  # ADD1
import website.ImageForgeryDetection.noise_variance as nvar
import website.ImageForgeryDetection.copy_move_cfa as cfa
import website.ImageForgeryDetection.copy_move_sift as sift

from optparse import OptionParser
from json import dumps
from pdf2image import convert_from_path

from website.VideoForgeryDetection.detect_video import detect_video_forgery
from PIL import Image
from PIL.ExifTags import TAGS

# Create your views here.

fileurl = ''
inputImageUrl = ''
result = {}
inputVideoUrl = ''
fileVideoUrl = ''
infoDict = {}
inputImage=''


def getMetaData(path):
    global infoDict
    # CODE for metadata starts - using Python API instead of subprocess
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS
        
        image = Image.open(path)
        exif_data = image._getexif()
        
        if exif_data:
            for tag_id, value in exif_data.items():
                tag_name = TAGS.get(tag_id, tag_id)
                infoDict[tag_name] = str(value)
        
        # Also get basic image info
        infoDict['Format'] = image.format
        infoDict['Size'] = str(image.size)
        infoDict['Mode'] = image.mode
        
    except Exception as e:
        print(f"Error reading metadata: {e}")
        infoDict['Error'] = str(e)
    
    for k, v in infoDict.items():
        print(k, ':', v)
    if "Metadata" in infoDict.keys():
        del infoDict["Metadata"]
    # CODE for metadata ends


def get_video_metadata(filename):
    # Using Python-based metadata extraction instead of hachoir command
    properties = {}
    try:
        # Try to use ffprobe if available, otherwise use basic file info
        import os
        file_stats = os.stat(filename)
        properties['File Size'] = str(file_stats.st_size)
        properties['Last Modified'] = str(file_stats.st_mtime)
        
        # Optionally try to get video info using opencv
        try:
            import cv2
            video = cv2.VideoCapture(filename)
            if video.isOpened():
                frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = video.get(cv2.CAP_PROP_FPS)
                width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                properties['Frame Count'] = str(frame_count)
                properties['FPS'] = str(fps)
                properties['Resolution'] = f"{width}x{height}"
                video.release()
        except:
            pass
            
    except Exception as e:
        properties['Error'] = str(e)

    return properties


def index(request):
    return render(request, "index.html")


def video(request):
    return render(request, "video.html")


def image(request):
    return render(request, "image.html")


def pdf(request):
    return render(request, "pdf.html")


#pdf2image for loop
def runPdf2image(request):
    global filePdfUrl, inputPdfUrl
    if request.POST.get('run'):
        inputPdf = request.FILES['input_pdf'] if 'input_pdf' in request.FILES else None
        if inputPdf:
            fs = FileSystemStorage()
            file = fs.save(inputPdf.name, inputPdf)
            fileurl = fs.url(file)
            inputPdfUrl = '../media/' + inputPdf.name
            fileurl = os.getcwd() + '/media/' + inputPdf.name
            images = convert_from_path(fileurl)
            imageurl = []
            pdfImagesResults=[]
            for i in range(len(images)):
                # Save pages as images in the pdf
                images[i].save(fileurl.strip(".pdf") + 'page' + str(i) + '.jpg', 'JPEG')
                #This list is used to generate table on pdf.html
                pageName=inputPdf.name.strip(".pdf") + 'page' + str(i) + '.jpg'
                imageurl.append('../media/' + pageName)
                imagefileurl = os.getcwd()  +'/media/'+pageName
                res = FID().predict_result(imagefileurl)
                result = {'type': res[0], 'confidence': res[1]}
                pdfImagesResults.append(result)
            res=zip(imageurl,pdfImagesResults)

        return render(request, "pdf.html", {'input_pdf': inputPdfUrl, 'pdf_img': res,})

    if request.POST.get('passImage'):
            global inputImageUrl, inputImage
            inputImage=''
            counter = request.POST.get('passImage')
            inputImageUrl = request.POST.get('image_url-'+counter)
            return render(request, "image.html",{'input_image': inputImageUrl,})



def runAnalysis(request):
    global fileurl, inputImageUrl, result, infoDict, inputImage
    
    if request.POST.get('run'):
        try:
            inputImage = ''
            if inputImageUrl == '' or 'input_image' in request.FILES:   
                inputImg = request.FILES['input_image'] if 'input_image' in request.FILES else None
                if inputImg:
                    fs = FileSystemStorage()
                    file = fs.save(inputImg.name, inputImg)
                    fileurl = os.getcwd() + fs.url(file)
                    inputImageUrl = '../media/' + inputImg.name
            elif inputImageUrl != '':
                fileurl = os.getcwd() + '/media/' + os.path.basename(inputImageUrl)

            # Clear metadata for new analysis
            infoDict.clear()
            getMetaData(fileurl)
            print('fileurl---------------------------', fileurl)
            
            try:
                res = FID().predict_result(fileurl)
                print(f"Analysis result: {res}")
            except Exception as e:
                print(f"Error in FID prediction: {e}")
                import traceback
                traceback.print_exc()
                res = ('Unknown', '50.00')

            result = {'type': res[0], 'confidence': res[1]}
            inputImage = inputImageUrl
            inputImageUrl = ''
            
            return render(request, "image.html",
                          {'result': result, 'input_image': inputImage, 'metadata': list(infoDict.items())})
                          
        except Exception as e:
            print(f"Error in runAnalysis: {e}")
            import traceback
            traceback.print_exc()
            return render(request, "image.html", 
                          {'result': {'type': 'Error', 'confidence': 0, 'error': str(e)}, 
                           'input_image': '', 'metadata': []})
    
    # If not POST request, just render the image page
    return render(request, "image.html", {'result': {}, 'input_image': '', 'metadata': []})


def runVideoAnalysis(request):
    global inputVideoUrl, fileVideoUrl
    if request.POST.get('run'):
        input_video = request.FILES['input_video'] if 'input_video' in request.FILES else None
        if input_video:
            fs = FileSystemStorage()
            file = fs.save(input_video.name, input_video)
            inputVideoUrl = '../media/' + input_video.name
            fileVideoUrl = os.getcwd() + '/media/' + input_video.name
            # getProcessingVideo()
            return render(request, "video.html", {'input_video': inputVideoUrl, })

    if request.POST.get('detect'):
        properties = get_video_metadata(fileVideoUrl)
        result = detect_video_forgery(fileVideoUrl)
        return render(request, "video.html",
                      {'input_video': inputVideoUrl, 'result': result, 'metadata': properties.items()})


def getImages(request):
    from urllib.parse import unquote
    global fileurl, inputImageUrl, result, inputImage
    
    # Decode URL-encoded characters in fileurl
    decoded_fileurl = unquote(fileurl) if fileurl else fileurl
    
    outputImageUrl = "../media/tempresaved.jpg"
    try:
        if request.POST.get('mask'):
            FID().genMask(decoded_fileurl)
            return render(request, "image.html", {'url': outputImageUrl, 'input_image': inputImage, 'result': result,
                                                  'metadata': list(infoDict.items())})

        if request.POST.get('ela'):
            FID().show_ela(decoded_fileurl)
            return render(request, "image.html", {'url': outputImageUrl, 'input_image': inputImage, 'result': result,
                                                  'metadata': list(infoDict.items())})

        if request.POST.get('edge_map'):
            FID().detect_edges(decoded_fileurl)
            return render(request, "image.html", {'url': outputImageUrl, 'input_image': inputImage, 'result': result,
                                                  'metadata': list(infoDict.items())})

        if request.POST.get('lum_gradiend'):
            outputImageUrl = "../media/luminance_gradient.tiff"
            FID().luminance_gradient(decoded_fileurl)
            return render(request, "image.html", {'url': outputImageUrl, 'input_image': inputImage, 'result': result,
                                                  'metadata': list(infoDict.items())})
    except Exception as e:
        print(f"Error in getImages: {e}")
        import traceback
        traceback.print_exc()
        return render(request, "image.html", 
                      {'error': f'Error processing image: {str(e)}', 'input_image': inputImage, 
                       'result': result, 'metadata': list(infoDict.items())})

    if request.POST.get('na'):
        try:
            FID().apply_na(decoded_fileurl)
            return render(request, "image.html", {'url': outputImageUrl, 'input_image': inputImage, 'result': result,
                                                  'metadata': list(infoDict.items())})
        except Exception as e:
            print(f"Error in apply_na: {e}")
            import traceback
            traceback.print_exc()
            return render(request, "image.html", 
                          {'error': f'Error processing image: {str(e)}', 'input_image': inputImage, 
                           'result': result, 'metadata': list(infoDict.items())})
    
    if request.POST.get('copy_move_sift'):
        try:
            cmsift = sift.CopyMoveSIFT(decoded_fileurl)
            return render(request, "image.html", {'url': outputImageUrl, 'input_image': inputImage, 'result': result,
                                                  'metadata': list(infoDict.items())})
        except Exception as e:
            print(f"Error in copy_move_sift: {e}")
            import traceback
            traceback.print_exc()
            return render(request, "image.html", 
                          {'error': f'Error processing image: {str(e)}', 'input_image': inputImage, 
                           'result': result, 'metadata': list(infoDict.items())})
