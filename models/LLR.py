import torch 
import torch.nn as nn
import torch.nn.functional as F

class ResizeTransformer_block(nn.Module):

    def __init__(self, resize_factor, mode='bilinear'):
        super().__init__()
        self.factor = resize_factor
        self.mode = mode

    def forward(self, x):
        if self.factor < 1:
            # resize first to save memory
            x = F.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)
            x = self.factor * x

        elif self.factor > 1:
            # multiply first to save memory
            x = self.factor * x
            x = F.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)

        return x


class SpatialTransformer_block(nn.Module):
    def __init__(self, mode='bilinear'):
        super().__init__()
        self.mode = mode

    def forward(self, src, flow):
        shape = flow.shape[2:]  # 获取输入的空间维度 (H, W)

        # 创建网格坐标
        vectors = [torch.arange(0, s) for s in shape]
        grids = torch.meshgrid(vectors, indexing='ij')
        grid = torch.stack(grids)  # (2, H, W)
        grid = torch.unsqueeze(grid, 0)  # 添加 batch 维度 -> (1, 2, H, W)
        grid = grid.type(torch.FloatTensor).to(flow.device)

        # 将网格坐标加上光流偏移
        new_locs = grid + flow  # (B, 2, H, W)
        for i in range(len(shape)):  # 将坐标归一化到 [-1, 1]
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        # 调整维度以适配 grid_sample 的输入格式
        new_locs = new_locs.permute(0, 2, 3, 1)  # (B, H, W, 2)
        new_locs = new_locs[..., [1, 0]]  # 交换坐标顺序 (H, W) -> (y, x)

        # 使用 grid_sample 进行插值采样
        return F.grid_sample(src, new_locs, align_corners=True, mode=self.mode)


class LK_encoder(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=7, stride=1, padding=3, bias=False, batchnorm=False):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.bias = bias
        self.batchnorm = batchnorm
        
        super(LK_encoder, self).__init__()
        
        self.layer_regularKernel = self.encoder_LK_encoder(self.in_channels, self.out_channels, kernel_size = 3, stride=1, padding=1, bias=self.bias, batchnorm = self.batchnorm)
        self.layer_largeKernel = self.encoder_LK_encoder(self.in_channels, self.out_channels, kernel_size = self.kernel_size, stride=self.stride, padding=self.padding, bias=self.bias, batchnorm = self.batchnorm)
        self.layer_oneKernel = self.encoder_LK_encoder(self.in_channels, self.out_channels, kernel_size = 1, stride=1, padding=0, bias=self.bias, batchnorm = self.batchnorm)
        self.layer_nonlinearity = nn.PReLU()
        # self.layer_batchnorm = nn.BatchNorm2d(num_features = self.out_channels)
    def encoder_LK_encoder(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False, batchnorm=False):
        if batchnorm:
            layer = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias),
                nn.BatchNorm2d(out_channels))
        else:
            layer = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias))
        return layer
    def forward(self, inputs):
        # print(self.layer_regularKernel)
        regularKernel = self.layer_regularKernel(inputs)
        largeKernel = self.layer_largeKernel(inputs)
        oneKernel = self.layer_oneKernel(inputs)
        # if self.layer_indentity:
        outputs = regularKernel + largeKernel + oneKernel + inputs
        # else:
        # outputs = regularKernel + largeKernel + oneKernel
        # if self.batchnorm:
            # outputs = self.layer_batchnorm(self.layer_batchnorm)
        return self.layer_nonlinearity(outputs)


class Correlation(nn.Module):
    def __init__(self, max_disp=1, kernel_size=1, stride=1):
        assert kernel_size == 1, "kernel_size other than 1 is not implemented"
        assert stride == 1, "stride other than 1 is not implemented"
        super().__init__()

        self.max_disp = max_disp
        self.padlayer = nn.ConstantPad2d(max_disp, 0)  

    def forward(self, x_1, x_2):
        # print('x12: ',x_1.size(),x_2.size())
        x_2 = self.padlayer(x_2)
        # print('x2: ',x_2.size())
        offsetx, offsety = torch.meshgrid([torch.arange(0, 2 * self.max_disp + 1), 
                                           torch.arange(0, 2 * self.max_disp + 1)], indexing='ij')
        # print('offsetxy: ',offsetx.size(), offsety.size())
        
        h, w = x_1.shape[2], x_1.shape[3] 
        x_out = torch.cat([torch.mean(x_1 * x_2[:, :, dx:dx+h, dy:dy+w], 1, keepdim=True)
                           for dx, dy in zip(offsetx.reshape(-1), offsety.reshape(-1))], 1)  
        # print('x_out: ',x_out.size())
        return x_out



class LCCA(nn.Module):
    def __init__(self, max_disp, in_chs, out_chs, r=1):
        super(LCCA, self).__init__()
        self.Corr = Correlation(max_disp=max_disp)
        self.conv1 = nn.Conv2d((2*max_disp+1)**2, (2*max_disp+1)**2, 
                               kernel_size=3, stride=1, padding=1, bias=False)
        
        self.conv2 = nn.Conv2d((2*max_disp+1)**2+in_chs*2, out_chs, 
                               kernel_size=3, stride=1, padding=1, bias=False)
        
        # self.conv2 = nn.Conv2d(in_chs*2, out_chs, 
        #                        kernel_size=3, stride=1, padding=1, bias=False)
        # self.conv3 = nn.Conv2d(out_chs*2, out_chs, 
        #                        kernel_size=3, stride=1, padding=1, bias=False)
        
        inter_channels = int(out_chs // r) 
        
        self.local_att = nn.Sequential(
            nn.Conv2d(out_chs, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, out_chs, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(out_chs),
        )

        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_chs, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, out_chs, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(out_chs),
        )
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x_1, x_2, x_3, mask, l=3):
        
        # Local Corr
        scale_factor = 1.0 / 2 ** l
        mask_l = F.interpolate(mask, scale_factor=scale_factor, mode='bilinear', align_corners=False)
        x21 = self.conv2(torch.cat([x_1, self.conv1(self.Corr(x_1, x_2)*mask_l), x_2], dim=1))
        x23 = self.conv2(torch.cat([x_3, self.conv1(self.Corr(x_3, x_2)*mask_l), x_2], dim=1))
        # CA
        z = x21 + x23
        w = self.sigmoid(self.local_att(z) + self.global_att(z))
        return 2 * x21 * w + 2 * x23 * (1 - w)
        # return x21 + x21*w + w23 + x23*(1 - w)
    
        # x21 = self.conv2(torch.cat((x_1, x_2), dim=1))
        # x23 = self.conv2(torch.cat((x_3, x_2), dim=1))
        # return self.conv3(torch.cat((x21,x23),dim=1))
        
        
    
class LLRnet(nn.Module):
    def __init__(self, in_channel, start_channel):
        super(LLRnet, self).__init__()
        
        self.in_channel = in_channel
        bias_opt = True
        self.ch = [start_channel,start_channel*2,start_channel*4,start_channel*8]

        self.ec1_1 = self.encoder(self.in_channel, self.ch[0], stride=2, bias=bias_opt)
        self.ec1_2 = self.encoder(self.ch[0], self.ch[0], bias=bias_opt)
        
        self.ec2_1 = self.encoder(self.ch[0], self.ch[1], stride=2, bias=bias_opt)
        self.ec2_2 = LK_encoder(self.ch[1], self.ch[1], kernel_size=7, stride=1, padding=3, bias=bias_opt)
        
        self.ec3_1 = self.encoder(self.ch[1], self.ch[2], stride=2, bias=bias_opt)
        self.ec3_2 = LK_encoder(self.ch[2], self.ch[2], kernel_size=7, stride=1, padding=3, bias=bias_opt)
        
        self.ec4_1 = self.encoder(self.ch[2], self.ch[3], stride=2, bias=bias_opt)
        self.ec4_2 = LK_encoder(self.ch[3], self.ch[3], kernel_size=7, stride=1, padding=3, bias=bias_opt)
                
        self.ResizeTransformer = ResizeTransformer_block(resize_factor=2, mode='bilinear')
        self.SpatialTransformer = SpatialTransformer_block()
        self.mask_up = nn.Sequential(
            nn.Conv2d(self.ch[0]*3+2, self.ch[0]*3+2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.ch[0]*3+2, 2*2*9, 1, padding=0))
        
        # dec3
        self.llca3 = LCCA(max_disp=3,in_chs=self.ch[3],out_chs=self.ch[3],r=1)
        self.flow_head3 = self.flow_head(in_channels=self.ch[3])
        
        # dec2
        self.llca2 = LCCA(max_disp=3,in_chs=self.ch[2],out_chs=self.ch[2],r=1)
        self.flow_head2 = self.flow_head(in_channels=self.ch[2])

        # dec1
        self.llca1 = LCCA(max_disp=4,in_chs=self.ch[1],out_chs=self.ch[1],r=1)
        self.flow_head1 = self.flow_head(in_channels=self.ch[1])
        
        # dec0
        self.llca0 = LCCA(max_disp=6,in_chs=self.ch[0],out_chs=self.ch[0],r=2)
        self.flow_head0= self.flow_head(in_channels=self.ch[0])


    def encoder(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1,
                bias=False, batchnorm=False):
        if batchnorm:
            layer = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias),
                nn.BatchNorm2d(out_channels),
                nn.PReLU())
        else:
            layer = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias),
                nn.PReLU())
        return layer
    
    def flow_head(self, in_channels, kernel_size=3, stride=1, padding=1, bias=False):
        layer = nn.Sequential(
            nn.Conv2d(in_channels, in_channels//2, kernel_size, stride=stride, padding=padding, bias=bias),
            nn.BatchNorm2d(in_channels//2),
            nn.PReLU(),
            nn.Conv2d(in_channels//2, 2, kernel_size, stride=stride, padding=padding, bias=bias)
            )
        return layer


    
    def extract_fea(self,x_in):
        e0 = self.ec1_1(x_in)
        e0 = self.ec1_2(e0)

        e1 = self.ec2_1(e0)
        e1 = self.ec2_2(e1)

        e2 = self.ec3_1(e1)
        e2 = self.ec3_2(e2)
        
        e3 = self.ec4_1(e2)
        e3 = self.ec4_2(e3)


        return [e0,e1,e2,e3]
    
    def upsample_flow(self, flow, mask):
        """ Upsample flow field [H/2, W/2, 2] -> [H, W, 2] using convex combination """
        N, _, H, W = flow.shape
        mask = mask.view(N, 1, 9, 2, 2, H, W)  
        mask = torch.softmax(mask, dim=2) 

        up_flow = F.unfold(2 * flow, [3, 3], padding=1) 
        up_flow = up_flow.view(N, 2, 9, 1, 1, H, W) 

        up_flow = torch.sum(mask * up_flow, dim=2)
        up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)  
        return up_flow.reshape(N, 2, 2 * H, 2 * W)

    

    def forward(self, img_1, img_3, img_2_sff, mask):
        ''' in: (2B,1,H,W)
        '''
        enc_feats_1 = self.extract_fea(img_1)
        enc_feats_2 = self.extract_fea(img_2_sff)
        enc_feats_3 = self.extract_fea(img_3)
        flow_list = []
        mask = F.interpolate(mask, scale_factor=0.5, mode="bilinear", align_corners=False)
        

        # for i, enc in enumerate(enc_feats_1):
        #     print(f'enc-{i}: ',enc.size())
        
        
        flow3 = self.flow_head3(self.llca3(enc_feats_1[3],enc_feats_2[3],enc_feats_3[3],mask,l=3)) # (2B,2,H//16,W//16)
        # print('flow3: ',flow3.size())
        flow3_up = self.ResizeTransformer(flow3)
        enc_feats_2[2] = self.SpatialTransformer(enc_feats_2[2], flow3_up)
        flow_list.append(flow3)
        
        flow2 = flow3_up + self.flow_head2(self.llca2(enc_feats_1[2],enc_feats_2[2],enc_feats_3[2],mask,l=2)) # (2B,2,H//8,W//8)
        # print('flow2: ',flow2.size())
        flow2_up = self.ResizeTransformer(flow2)
        enc_feats_2[1] = self.SpatialTransformer(enc_feats_2[1], flow2_up)
        flow_list.append(flow2)
        
        flow1 = flow2_up + self.flow_head1(self.llca1(enc_feats_1[1],enc_feats_2[1],enc_feats_3[1],mask,l=1)) # (2B,2,H//4,W//4)
        # print('flow1: ',flow1.size())
        flow1_up = self.ResizeTransformer(flow1)
        enc_feats_2[0] = self.SpatialTransformer(enc_feats_2[0], flow1_up)
        flow_list.append(flow1)

        flow0 = flow1_up + self.flow_head0(self.llca0(enc_feats_1[0],enc_feats_2[0],enc_feats_3[0],mask,l=0)) # (2B,2,H//2,W//2)
        # print('flow0: ',flow0.size())
        flow_list.append(flow0)
        
        mask0 = self.mask_up(torch.cat((enc_feats_1[0],
                                    self.SpatialTransformer(enc_feats_2[0], flow0),
                                    flow0,
                                    enc_feats_3[0]),1
                                    )
                          )
        
        return self.upsample_flow(flow0,mask0), flow_list
        
        # return self.ResizeTransformer(flow0), flow_list



class Framework(nn.Module):
    def __init__(self,inchannel):
        super(Framework, self).__init__()
        self.defnet = LLRnet(1,inchannel)
        self.STN = SpatialTransformer_block()

    def forward(self, img_1, img_3, img_2_sff_1, img_2_sff_2, mask1, mask2): #(B,1,H,W)
        
        input = torch.cat((img_2_sff_1, img_2_sff_2), 0) #(2B,1,H,W)
        mask = torch.cat((mask1, mask2), 0) #(2B,1,H,W)
        
        f_xy, flow_list = self.defnet(img_1.repeat(2, 1, 1, 1),
                                    img_3.repeat(2, 1, 1, 1),
                                    input,mask) #(2B,1,H,W) --> (2B,2,H,W)
        # print('f_xy: ',f_xy.size())
                
        img_warp = self.STN(input, f_xy) #(2B,1,H,W)
        mask_warp = self.STN(mask, f_xy) #(2B,1,H,W)
        
        
        img_list,mask_list = [],[]
        for i, flow in enumerate(flow_list):
            scale_factor = 1.0 / 2 ** (4-i)
            img_list.append(self.STN(F.interpolate(input, scale_factor=scale_factor, mode='bilinear', align_corners=False), 
                                     flow
                                     )
                            )
            mask_list.append(self.STN(F.interpolate(mask, scale_factor=scale_factor, mode='bilinear', align_corners=False), 
                                     flow
                                     )
                            )
                
        
        return f_xy,img_warp,mask_warp, flow_list,img_list,mask_list

    
    
def print_memory_usage(device):
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    print(f"Allocated Memory: {allocated / 1024**2:.2f} MB")
    print(f"Reserved Memory: {reserved / 1024**2:.2f} MB")



if __name__ == '__main__':
    # x_1 = torch.randn(2, 36, 256, 256)  # 形状 (batch_size, channels, height, width)
    # x_2 = torch.randn(2, 36, 256, 256)  # 形状 (batch_size, channels, height, width)

    # corr = Correlation(max_disp=1)
    
    # x_out = corr(x_1,x_2)
    
    
    img_1 = torch.randn(2, 1, 512, 512)
    img_3 = torch.randn(2, 1, 512, 512)
    img_2_sff_1 = torch.randn(2, 1, 512, 512)
    img_2_sff_2 = torch.randn(2, 1, 512, 512)
    mask1 = torch.randn(2, 1, 512, 512)
    mask2 = torch.randn(2, 1, 512, 512)

    net = Framework(inchannel=16)
    
    out = net(img_1, img_3, img_2_sff_1, img_2_sff_2, mask1, mask2)
    