import os
import math
import random
import numpy as np 
from PIL import Image

mina = 0.000000001
def gen_line(p1, p2):
    denominator = p2[1] - p1[1]
    if denominator == 0:
        denominator = mina
    k = (p2[0] - p1[0]) / denominator
    b = p1[0] - (k * p1[1])
    return k, b

def func_line(x, k, b):
    y = k * x + b
    return y

def gen_flow(height, width, k, b, line_width=5, fold_width=10, dis_k=0.1):
    grid_x = np.tile(np.expand_dims(np.arange(width), 0), [height, 1])
    grid_y = np.tile(np.expand_dims(np.arange(height), 1), [1, width])
    pos_x = grid_x.flatten()
    pos_y = grid_y.flatten()
    dis = (k * pos_x - pos_y + b) / (math.sqrt(k ** 2 + 1))
    # dis = 1 / dis
    dis = dis.reshape((height, width))
    sign = np.zeros_like(dis)
    mask = np.zeros_like(dis)
    sign[dis > 0] = 1
    sign[dis < 0] = -1

    dis_abs = np.abs(dis)
    mask[dis_abs <= line_width] = 0
    mask[dis_abs > line_width] = 1

    # dis = dis * 10
    # max_dis = np.max(dis)
    # min_dis = np.min(dis)
    # print(max_dis, min_dis)
    # dis = (max_dis - dis) * sign + (min_dis - dis) * (1 - sign)

    mask_dis = np.ones_like(dis)
    mask_dis2 = np.ones_like(dis)
    dis_width = fold_width - line_width
    mask_dis[dis_abs < line_width] = 0
    mask_dis[dis_abs >= line_width] = 1
    mask_dis2[dis_abs < fold_width] = 0
    mask_dis2[dis_abs >= fold_width] = 1
    
    # dis_abs[dis_abs >= dis_width] = fold_width
    dis_abs_s = np.zeros_like(dis_abs)
    dis_abs_s2 = np.zeros_like(dis_abs)
    dis_k = -dis_k
    dis_b = dis_width - dis_k * line_width
    dis_abs_s = dis_k * dis_abs + dis_b
    dis_abs_s[dis_abs_s < 0] = 0
    dis_abs_s2 = dis_abs_s * mask_dis2 + dis_abs * (1 - mask_dis2)
    dis_abs_s = dis_abs_s * mask_dis + dis_abs * (1 - mask_dis)

    dis = dis_abs_s * sign
    dis2 = dis_abs_s2 * (-sign)

    if k == 0:
        k_T = 1 / mina
    else:
        k_T = 1 / k

    angle = angle = math.atan(k_T)
    sin_p = math.sin(angle)
    cos_p = math.cos(angle)

    flow = np.zeros((height, width, 2), dtype=np.float32)
    flow2 = np.zeros((height, width, 2), dtype=np.float32)
    if k > 0:
        flow[:, :, 0] = (dis * cos_p)
        flow[:, :, 1] = -(dis * sin_p)
        flow2[:, :, 0] = (dis2 * cos_p)
        flow2[:, :, 1] = -(dis2 * sin_p)
    else:
        flow[:, :, 0] =  -(dis * cos_p)
        flow[:, :, 1] = (dis * sin_p)
        flow2[:, :, 0] =  -(dis2 * cos_p)
        flow2[:, :, 1] = (dis2 * sin_p)

    # print(np.max(flow), np.min(flow))
    return flow, flow2, mask

import numpy as np
import matplotlib.pyplot as plt

def make_color_wheel():
    """
    Generate color wheel according Middlebury color code
    :return: Color wheel
    """
    RY = 15
    YG = 6
    GC = 4
    CB = 11
    BM = 13
    MR = 6

    ncols = RY + YG + GC + CB + BM + MR

    colorwheel = np.zeros([ncols, 3])

    col = 0

    # RY
    colorwheel[0:RY, 0] = 255
    colorwheel[0:RY, 1] = np.transpose(np.floor(255*np.arange(0, RY) / RY))
    col += RY

    # YG
    colorwheel[col:col+YG, 0] = 255 - np.transpose(np.floor(255*np.arange(0, YG) / YG))
    colorwheel[col:col+YG, 1] = 255
    col += YG

    # GC
    colorwheel[col:col+GC, 1] = 255
    colorwheel[col:col+GC, 2] = np.transpose(np.floor(255*np.arange(0, GC) / GC))
    col += GC

    # CB
    colorwheel[col:col+CB, 1] = 255 - np.transpose(np.floor(255*np.arange(0, CB) / CB))
    colorwheel[col:col+CB, 2] = 255
    col += CB

    # BM
    colorwheel[col:col+BM, 2] = 255
    colorwheel[col:col+BM, 0] = np.transpose(np.floor(255*np.arange(0, BM) / BM))
    col += + BM

    # MR
    colorwheel[col:col+MR, 2] = 255 - np.transpose(np.floor(255 * np.arange(0, MR) / MR))
    colorwheel[col:col+MR, 0] = 255

    return colorwheel

def compute_color(u, v):
    """
    compute optical flow color map
    :param u: optical flow horizontal map
    :param v: optical flow vertical map
    :return: optical flow in color code
    """
    [h, w] = u.shape
    img = np.zeros([h, w, 3])
    nanIdx = np.isnan(u) | np.isnan(v)
    u[nanIdx] = 0
    v[nanIdx] = 0

    colorwheel = make_color_wheel()
    ncols = np.size(colorwheel, 0)

    rad = np.sqrt(u**2+v**2)

    a = np.arctan2(-v, -u) / np.pi

    fk = (a+1) / 2 * (ncols - 1) + 1

    k0 = np.floor(fk).astype(int)

    k1 = k0 + 1
    k1[k1 == ncols+1] = 1
    f = fk - k0

    for i in range(0, np.size(colorwheel,1)):
        tmp = colorwheel[:, i]
        col0 = tmp[k0-1] / 255
        col1 = tmp[k1-1] / 255
        col = (1-f) * col0 + f * col1

        idx = rad <= 1
        col[idx] = 1-rad[idx]*(1-col[idx])
        notidx = np.logical_not(idx)

        col[notidx] *= 0.75
        img[:, :, i] = np.uint8(np.floor(255 * col*(1-nanIdx)))

    return img

def flow_to_image(flow):
    """
    Convert flow into middlebury color code image
    :param flow: optical flow map
    :return: optical flow image in middlebury color
    """
    u = flow[:, :, 0]
    v = flow[:, :, 1]

    maxu = -999.
    maxv = -999.
    minu = 999.
    minv = 999.
    UNKNOWN_FLOW_THRESH = 1e7
    SMALLFLOW = 0.0
    LARGEFLOW = 1e8

    idxUnknow = (abs(u) > UNKNOWN_FLOW_THRESH) | (abs(v) > UNKNOWN_FLOW_THRESH)
    u[idxUnknow] = 0
    v[idxUnknow] = 0

    maxu = max(maxu, np.max(u))
    minu = min(minu, np.min(u))

    maxv = max(maxv, np.max(v))
    minv = min(minv, np.min(v))

    rad = np.sqrt(u ** 2 + v ** 2)
    maxrad = max(-1, np.max(rad))

    u = u/(maxrad + np.finfo(float).eps)
    v = v/(maxrad + np.finfo(float).eps)

    img = compute_color(u, v)

    idx = np.repeat(idxUnknow[:, :, np.newaxis], 3, axis=2)
    img[idx] = 0

    return np.uint8(img)

def dense_flow(flow):
    flow_img = flow_to_image(flow)
    return flow_img
    # plt.figure()
    # plt.imshow(flow_img)
    # plt.axis('off')
    # plt.show()

def sparse_flow(flow, X=None, Y=None, stride=1):
    flow = flow.copy()
    flow[:,:,0] = -flow[:,:,0]
    if X is None:
        height, width, _ = flow.shape
        xx = np.arange(0,height,stride)
        yy = np.arange(0,width,stride)
        X, Y= np.meshgrid(xx,yy)
        X = X.flatten()
        Y = Y.flatten()

        # sample
        sample_0 = flow[:, :, 0][xx]
        sample_0 = sample_0.T
        sample_x = sample_0[yy]
        sample_x = sample_x.T
        sample_1 = flow[:, :, 1][xx]
        sample_1 = sample_1.T
        sample_y = sample_1[yy]
        sample_y = sample_y.T

        sample_x = sample_x[:,:,np.newaxis]
        sample_y = sample_y[:,:,np.newaxis]
        new_flow = np.concatenate([sample_x, sample_y], axis=2)
    flow_x = new_flow[:, :, 0].flatten()
    flow_y = new_flow[:, :, 1].flatten()
    
    # display
    ax = plt.gca()
    ax.xaxis.set_ticks_position('top')
    ax.invert_yaxis()
    # plt.quiver(X,Y, flow_x, flow_y, angles="xy", color="#666666")
    ax.quiver(X,Y, flow_x, flow_y, color="#666666", headwidth=10, headlength=10)
    ax.grid()
    # plt.xlim(0, 500)
    # plt.ylim(500, 0)
    plt.axis('off')
    # ax.legend()
    plt.draw()
    plt.show()
    


import numpy as np

def image_warp(im, flow, mode='bilinear'):
    """Performs a backward warp of an image using the predicted flow.
    numpy version

    Args:
        im: input image. ndim=2, 3 or 4, [[num_batch], height, width, [channels]]. num_batch and channels are optional, default is 1.
        flow: flow vectors. ndim=3 or 4, [[num_batch], height, width, 2]. num_batch is optional
        mode: interpolation mode. 'nearest' or 'bilinear'
    Returns:
        warped: transformed image of the same shape as the input image.
    """
    # assert im.ndim == flow.ndim, 'The dimension of im and flow must be equal '
    flag = 4
    if im.ndim == 2:
        height, width = im.shape
        num_batch = 1
        channels = 1
        im = im[np.newaxis, :, :, np.newaxis]
        flow = flow[np.newaxis, :, :]
        flag = 2
    elif im.ndim == 3:
        height, width, channels = im.shape
        num_batch = 1
        im = im[np.newaxis, :, :]
        flow = flow[np.newaxis, :, :]
        flag = 3
    elif im.ndim == 4:
        num_batch, height, width, channels = im.shape
        flag = 4
    else:
        raise AttributeError('The dimension of im must be 2, 3 or 4')

    max_x = width - 1
    max_y = height - 1
    zero = 0

    # We have to flatten our tensors to vectorize the interpolation
    im_flat = np.reshape(im, [-1, channels])
    flow_flat = np.reshape(flow, [-1, 2])

    # Floor the flow, as the final indices are integers
    flow_floor = np.floor(flow_flat).astype(np.int32)

    # Construct base indices which are displaced with the flow
    pos_x = np.tile(np.arange(width), [height * num_batch])
    grid_y = np.tile(np.expand_dims(np.arange(height), 1), [1, width])
    pos_y = np.tile(np.reshape(grid_y, [-1]), [num_batch])

    x = flow_floor[:, 0]
    y = flow_floor[:, 1]

    x0 = pos_x + x
    y0 = pos_y + y

    x0 = np.clip(x0, zero, max_x)
    y0 = np.clip(y0, zero, max_y)

    dim1 = width * height
    batch_offsets = np.arange(num_batch) * dim1
    base_grid = np.tile(np.expand_dims(batch_offsets, 1), [1, dim1])
    base = np.reshape(base_grid, [-1])

    base_y0 = base + y0 * width

    if mode == 'nearest':
        idx_a = base_y0 + x0
        warped_flat = im_flat[idx_a]
    elif mode == 'bilinear':
        # The fractional part is used to control the bilinear interpolation.
        bilinear_weights = flow_flat - np.floor(flow_flat)

        xw = bilinear_weights[:, 0]
        yw = bilinear_weights[:, 1]

        # Compute interpolation weights for 4 adjacent pixels
        # expand to num_batch * height * width x 1 for broadcasting in add_n below
        wa = np.expand_dims((1 - xw) * (1 - yw), 1) # top left pixel
        wb = np.expand_dims((1 - xw) * yw, 1) # bottom left pixel
        wc = np.expand_dims(xw * (1 - yw), 1) # top right pixel
        wd = np.expand_dims(xw * yw, 1) # bottom right pixel

        x1 = x0 + 1
        y1 = y0 + 1

        x1 = np.clip(x1, zero, max_x)
        y1 = np.clip(y1, zero, max_y)

        base_y1 = base + y1 * width
        idx_a = base_y0 + x0
        idx_b = base_y1 + x0
        idx_c = base_y0 + x1
        idx_d = base_y1 + x1

        Ia = im_flat[idx_a]
        Ib = im_flat[idx_b]
        Ic = im_flat[idx_c]
        Id = im_flat[idx_d]

        warped_flat = wa * Ia + wb * Ib + wc * Ic + wd * Id
    warped = np.reshape(warped_flat, [num_batch, height, width, channels])

    if flag == 2:
        warped = np.squeeze(warped)
    elif flag == 3:
        warped = np.squeeze(warped, axis=0)
    else:
        pass
    warped = warped.astype(np.uint8)

    return warped

if __name__ == "__main__":
    height = 256
    width = 256
    # line_width = 10
    # fold_width = 20
    for kkk in range(100):
        line_width = random.randint(5, 20)
        fold_width = random.randint(line_width+1, 80)
        
        # two end points
        # 1 --> top line (0, x)
        # 2 --> right line (x, width)
        # 3 --> bottom line (height, x)
        # 4 --> left line (x, 0)
        k1 = random.randint(1, 4)
        k2 = random.randint(1, 4)
        while k1 == k2:
            k2 = random.randint(1, 4)
        
        if k1 == 1:
            x = random.randint(1, width-1)
            p1 = [0, x]
        elif k1 == 2:
            x = random.randint(1, height-1)
            p1 = [x, width]
        elif k1 == 3:
            x = random.randint(1, width-1)
            p1 = [height, x]
        else:
            x = random.randint(1, height-1)
            p1 = [x, 0]
        
        if k2 == 1:
            x = random.randint(1, width-1)
            p2 = [0, x]
        elif k2 == 2:
            x = random.randint(1, height-1)
            p2 = [x, width]
        elif k2 == 3:
            x = random.randint(1, width-1)
            p2 = [height, x]
        else:
            x = random.randint(1, height-1)
            p2 = [x, 0]

        # p1 = [0, 128]
        # p2 = [128, 256]
        
        # dis_k = random.uniform(0.001, 0.1)
        dis_k = random.uniform(0.00001, 0.1)
        k, b = gen_line(p1, p2)
        
        flow, flow2, mask = gen_flow(height, width, k, b, line_width, fold_width, dis_k)
        # flow = flow * 10
        # print(flow[:10,-10:,0])
        # print(flow[:10,-10:,1])
        flow_show1 = dense_flow(flow)
        flow_show2 = dense_flow(flow2)
        flow_show = np.concatenate([flow_show1, flow_show2], axis=1)
        Image.fromarray(flow_show).save('./tmp/flow_'+str(kkk).zfill(4)+'.png')
        # sparse_flow(flow2, stride=10)
        

        # img = np.asarray(Image.open('./0000.png'))
        # img = img[:256, :256]

        # deformed = image_warp(img, flow, mode='bilinear')  # nearest or bilinear
        # deformed = (deformed * mask).astype(np.uint8)
        # Image.fromarray(img).save('./deformed1.png')
        # Image.fromarray(deformed).save('./deformed2.png')

