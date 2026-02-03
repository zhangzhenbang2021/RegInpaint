import torch 
import torch.nn as nn
import torch.nn.functional as F
from .utils import DeformableAlignment
from .norm import use_spectral_norm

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
        # # print(self.layer_regularKernel)
        regularKernel = self.layer_regularKernel(inputs)
        largeKernel = self.layer_largeKernel(inputs)
        oneKernel = self.layer_oneKernel(inputs)
        # if self.layer_indentity:
        outputs = regularKernel + largeKernel + oneKernel + inputs

        return self.layer_nonlinearity(outputs)


class MRDA(nn.Module):
    def __init__(self, in_channels):
        super(MRDA, self).__init__()
        self.in_channels = in_channels
        self.mergin = nn.Conv2d(3 * in_channels, in_channels, 1, 1, 0)
        self.ResizeTransformer = ResizeTransformer_block(resize_factor=2.0)
        self.deform_align1 = DeformableAlignment(in_channels, in_channels, 3, padding=1, deform_groups=8)
        self.deform_align3 = DeformableAlignment(in_channels, in_channels, 3, padding=1, deform_groups=8)


    def forward(self, enc_feat_1, enc_feat_2, enc_feat_3, mask, pre_offset1=None, pre_offset3=None, l=3):
        # print('MRDA enc_feat_1, enc_feat_2, enc_feat_3: ',enc_feat_1.size(), enc_feat_2.size(), enc_feat_3.size())
        
        scale_factor = 1.0 / 2 ** l
        mask_l = F.interpolate(mask, scale_factor=scale_factor, mode='bilinear', align_corners=False)
        if pre_offset1 is not None:
            pre_offset1 = self.ResizeTransformer(pre_offset1)
            pre_offset3 = self.ResizeTransformer(pre_offset3)
            
        enc_feat_align_1, offset1 = self.deform_align1(enc_feat_1,torch.cat((enc_feat_1, enc_feat_2, mask_l), dim=1),pre_offset1)
        enc_feat_align_3, offset3 = self.deform_align3(enc_feat_3,torch.cat((enc_feat_3, enc_feat_2, mask_l), dim=1),pre_offset3)
        # print('enc_feat_align_1 enc_feat_align_3: ',enc_feat_align_1.size(), enc_feat_align_3.size())
        
        out = self.mergin(torch.cat((enc_feat_align_1, enc_feat_2, enc_feat_align_3), dim=1))
       
        return enc_feat_2 + out, offset1, offset3
        

class LGCA(nn.Module):
    def __init__(self, in_chs_1, in_chs_2, out_chs, r=1):
        super(LGCA, self).__init__()
        
        
        ## LGCA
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
        self.conv1 =  self.encoder(in_chs_1, out_chs, kernel_size=3, stride=1, bias=True)
        self.conv2 =  self.encoder(in_chs_2, out_chs, kernel_size=3, stride=1, bias=True)

        ## Conv
        # self.dc_1 = self.encoder(in_chs_1 + in_chs_2, in_chs_2, kernel_size=3, stride=1, bias=True)
        # self.dc_2 = self.encoder(in_chs_2, in_chs_2, kernel_size=3, stride=1, bias=True)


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
    
    def forward(self, x_1, x_2):
        ''' x_1:(B,C1,H,W) x_2:(B,C2,H,W)
        '''
        
        # CA 
        x_1 = self.conv1(x_1)
        x_2 = self.conv2(x_2) 
        z = x_1 + x_2
        w = self.sigmoid(self.local_att(z) + self.global_att(z))
        return 2 * x_1 * w + 2 * x_2 * (1 - w)

        # # Conv
        # return  self.dc_2(self.dc_1(torch.cat((x_1, x_2), 1)))

        
        
class MDRIN(nn.Module):
    def __init__(self, in_channel, n_classes, start_channel=8, vis=0):
        super(MDRIN, self).__init__()
        self.vis = vis
        self.in_channel = in_channel
        self.n_classes = n_classes
        self.start_channel = start_channel
        bias_opt = False
        batchnorm_opt = True
        self.ch = [start_channel,start_channel*2,start_channel*4,start_channel*8,start_channel*16]
        

        self.ec1_1 = self.encoder(self.in_channel, self.ch[0], bias=bias_opt, batchnorm=batchnorm_opt)
        self.ec1_2 = self.encoder(self.ch[0], self.ch[0], bias=bias_opt, batchnorm=batchnorm_opt)
        
        self.ec2_1 = self.encoder(self.ch[0], self.ch[1], stride=2, bias=bias_opt, batchnorm=batchnorm_opt)
        self.ec2_2 = LK_encoder(self.ch[1], self.ch[1], kernel_size=7, stride=1, padding=3, bias=bias_opt, batchnorm=batchnorm_opt)
        
        self.ec3_1 = self.encoder(self.ch[1], self.ch[2], stride=2, bias=bias_opt, batchnorm=batchnorm_opt)
        self.ec3_2 = LK_encoder(self.ch[2], self.ch[2], kernel_size=7, stride=1, padding=3, bias=bias_opt, batchnorm=batchnorm_opt)
        
        self.ec4_1 = self.encoder(self.ch[2], self.ch[3], stride=2, bias=bias_opt, batchnorm=batchnorm_opt)
        self.ec4_2 = LK_encoder(self.ch[3], self.ch[3], kernel_size=7, stride=1, padding=3, bias=bias_opt, batchnorm=batchnorm_opt)
        
        self.ec5_1 = self.encoder(self.ch[3], self.ch[4], stride=2, bias=bias_opt, batchnorm=batchnorm_opt)
        self.ec5_2 = LK_encoder(self.ch[4], self.ch[4], kernel_size=7, stride=1, padding=3, bias=bias_opt, batchnorm=batchnorm_opt)
        
        # dec1
        self.fea_completion1 = MRDA(self.ch[4])
        self.up1 = self.decoder(self.ch[4], self.ch[4])
        self.dc1 = LGCA(self.ch[4], self.ch[3], self.ch[3], r=2)

        # dec2
        self.fea_completion2 = MRDA(self.ch[3])
        self.up2 = self.decoder(self.ch[3], self.ch[3])
        self.dc2 = LGCA(self.ch[3], self.ch[2], self.ch[2], r=2)

        # dec3
        self.fea_completion3 = MRDA(self.ch[2])
        self.up3 = self.decoder(self.ch[2], self.ch[2])
        self.dc3 = LGCA(self.ch[2], self.ch[1], self.ch[1], r=1)

        # dec4
        self.fea_completion4 = MRDA(self.ch[1])
        self.up4 = self.decoder(self.ch[1], self.ch[1])
        self.dc4 = LGCA(self.ch[1], self.ch[0], self.ch[0], r=1)

        # dec5
        self.fea_completion5 = MRDA(self.ch[0])
        self.dc5_1 = self.encoder(self.ch[0], self.ch[0], kernel_size=3, stride=1, bias=bias_opt, batchnorm=batchnorm_opt)
        self.dc5_2 = self.outputs(self.ch[0], self.n_classes, kernel_size=3, stride=1, padding=1)
        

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

    def decoder(self, in_channels, out_channels, kernel_size=2, stride=2, padding=0,
                output_padding=0, bias=True):
        layer = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride,
                               padding=padding, output_padding=output_padding, bias=bias),
            nn.PReLU())
        return layer

    def outputs(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):

        layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.Tanh())

        return layer
    

    
    def extract_fea(self,x_in):
  
        e0 = self.ec1_2(self.ec1_1(x_in))

        e1 = self.ec2_2(self.ec2_1(e0))

        e2 = self.ec3_2(self.ec3_1(e1))
        
        e3 = self.ec4_2(self.ec4_1(e2))
        
        e4 = self.ec5_2(self.ec5_1(e3))

        return [e0,e1,e2,e3,e4]
    
    def forward(self, img_1, img_3, img_2_masked, mask_2):
        ''' in: (B,1,H,W)
        '''
        # extracting features 
        enc_feats_1 = self.extract_fea(img_1)
        enc_feats_2 = self.extract_fea(img_2_masked)
        enc_feats_3 = self.extract_fea(img_3)
        # print("\n".join([f"enc_feats_1 {i} {enc_feats_1[i].size()}" for i in range(len(enc_feats_1))]))
        # print("\n".join([f"enc_feats_2 {i} {enc_feats_2[i].size()}" for i in range(len(enc_feats_2))]))
        if self.vis:
            orgin_fea = enc_feats_2[1].clone()
            
        # decoder
        enc_feats_2[4],offset1_4,offset3_4 = self.fea_completion1(enc_feats_1[4],enc_feats_2[4],enc_feats_3[4],mask_2,None,None,l=4)
        enc_feats_2[3] = self.dc1(self.up1(enc_feats_2[4]),enc_feats_2[3])
        
        enc_feats_2[3],offset1_3,offset3_3 = self.fea_completion2(enc_feats_1[3],enc_feats_2[3],enc_feats_3[3],mask_2,offset1_4,offset3_4,l=3)
        enc_feats_2[2] = self.dc2(self.up2(enc_feats_2[3]),enc_feats_2[2])
        
        enc_feats_2[2],offset1_2,offset3_2 = self.fea_completion3(enc_feats_1[2],enc_feats_2[2],enc_feats_3[2],mask_2,offset1_3,offset3_3,l=2)
        enc_feats_2[1] = self.dc3(self.up3(enc_feats_2[2]),enc_feats_2[1])
        
        enc_feats_2[1],offset1_1,offset3_1 = self.fea_completion4(enc_feats_1[1],enc_feats_2[1],enc_feats_3[1],mask_2,offset1_2,offset3_2,l=1)
        enc_feats_2[0] = self.dc4(self.up4(enc_feats_2[1]),enc_feats_2[0])
        
        enc_feats_2[0],_,_ = self.fea_completion5(enc_feats_1[0],enc_feats_2[0],enc_feats_3[0],mask_2,offset1_1,offset3_1,l=0)
        out = self.dc5_2(self.dc5_1(enc_feats_2[0]))
        
        if self.vis:
            return out,orgin_fea,enc_feats_2[1]
        
        return out


class Framework(nn.Module):
    def __init__(self,inchannel, vis=0):
        super(Framework, self).__init__()
        self.defnet = MDRIN(1,1,inchannel,vis=vis)
        self.vis = vis

    def forward(self, img_1, img_3, img_2_masked, mask_2): #(B,1,H,W) # mask: 暗线0, 正常区域1
        
        if self.vis:
            out,fea1,fea2 = self.defnet(img_1, img_3, img_2_masked, mask_2) 
            return out,fea1,fea2
        else:
            out = self.defnet(img_1, img_3, img_2_masked, mask_2) 
            return out
    
def print_memory_usage(device):
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    print(f"Allocated Memory: {allocated / 1024**2:.2f} MB")
    print(f"Reserved Memory: {reserved / 1024**2:.2f} MB")





import torch
import torch.nn as nn
import torch.nn.functional as F

class BaseNetwork(nn.Module):
    def __init__(self):
        super(BaseNetwork, self).__init__()

    def print_network(self):
        if isinstance(self, list):
            self = self[0]
        num_params = 0
        for param in self.parameters():
            num_params += param.numel()
        print('Network [%s] was created. Total number of parameters: %.1f million. '
              'To see the architecture, do print(network).' % (type(self).__name__, num_params / 1000000))

    def init_weights(self, init_type='normal', gain=0.02):
        '''
        initialize network's weights
        init_type: normal | xavier | kaiming | orthogonal
        https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/9451e70673400885567d08a9e97ade2524c700d0/models/networks.py#L39
        '''
        def init_func(m):
            classname = m.__class__.__name__
            if classname.find('InstanceNorm2d') != -1:
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.constant_(m.weight.data, 1.0)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)
            elif hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
                if init_type == 'normal':
                    nn.init.normal_(m.weight.data, 0.0, gain)
                elif init_type == 'xavier':
                    nn.init.xavier_normal_(m.weight.data, gain=gain)
                elif init_type == 'xavier_uniform':
                    nn.init.xavier_uniform_(m.weight.data, gain=1.0)
                elif init_type == 'kaiming':
                    nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
                elif init_type == 'orthogonal':
                    nn.init.orthogonal_(m.weight.data, gain=gain)
                elif init_type == 'none':  # uses pytorch's default init method
                    m.reset_parameters()
                else:
                    raise NotImplementedError(
                        'initialization method [%s] is not implemented' % init_type)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)

        self.apply(init_func)

        # propagate to children
        for m in self.children():
            if hasattr(m, 'init_weights'):
                m.init_weights(init_type, gain)

class Discriminator(BaseNetwork):
    def __init__(self, in_channels=1, use_sigmoid=False, use_sn=True, init_weights=True):
        super(Discriminator, self).__init__()
        self.use_sigmoid = use_sigmoid
        cnum = 64
        self.encoder = nn.Sequential(
        use_spectral_norm(nn.Conv2d(in_channels=in_channels, out_channels=cnum,
            kernel_size=5, stride=2, padding=1, bias=False), use_sn=use_sn),
        nn.LeakyReLU(0.2, inplace=True),

        use_spectral_norm(nn.Conv2d(in_channels=cnum, out_channels=cnum*2,
            kernel_size=5, stride=2, padding=1, bias=False), use_sn=use_sn),
        nn.LeakyReLU(0.2, inplace=True),
        
        use_spectral_norm(nn.Conv2d(in_channels=cnum*2, out_channels=cnum*4,
            kernel_size=5, stride=2, padding=1, bias=False), use_sn=use_sn),
        nn.LeakyReLU(0.2, inplace=True),

        use_spectral_norm(nn.Conv2d(in_channels=cnum*4, out_channels=cnum*8,
            kernel_size=5, stride=1, padding=1, bias=False), use_sn=use_sn),
        nn.LeakyReLU(0.2, inplace=True),
        )

        self.classifier = nn.Conv2d(in_channels=cnum*8, out_channels=1, kernel_size=5, stride=1, padding=1)
        if init_weights:
            self.init_weights()


    def forward(self, x):
        x = self.encoder(x)
        label_x = self.classifier(x)
        if self.use_sigmoid:
            label_x = torch.sigmoid(label_x)
        return label_x


if __name__ == '__main__':

    img_1 = torch.randn(2, 1, 512, 512)
    img_3 = torch.randn(2, 1, 512, 512)
    img_2_masked = torch.randn(2, 1, 512, 512)
    mask_2 = torch.randn(2, 1, 512, 512)

    net = Framework(inchannel=16)
    
    out = net(img_1, img_3, img_2_masked, mask_2)
    