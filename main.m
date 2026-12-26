I0 = imread('im_0018.png');
I   =  imgaussfilt(I0,5);

[TSQAval, RLV, SR] =TSQA_cal(I0, I)