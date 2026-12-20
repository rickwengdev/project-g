// FP32, contiguous 1-D sequences, no padding.
// The caller specializes D (head width), H, G (blocks) and P (sites/half).
#include <metal_stdlib>
using namespace metal;
constant int L = 4+2*D;

kernel void moments(device const float *z, device float *summary,
                    uint index [[thread_position_in_grid]]) {
    const int h=index%H, f=index/H%2, block=index/(H*2);
    float s[L]={};
    for (int j=0;j<P;++j) {
        const int offset = ((block*2*P + j*2 + f)*H+h)*(D+1);
        float key = tanh(z[offset]);
        s[0]+=1.f; s[1]+=key; s[2]+=key*key;
        for(int d=0;d<D;d++){
            float u=z[offset+d+1];
            s[3]+=u*u;
            s[d+4]+=u;
            s[d+4+D]+=u*key;
        }
    }
    for(int i=0;i<L;++i)summary[index*L+i]=s[i];
}

inline void regress(thread const float* s, thread float* line) {
    float n=max(1.f,s[0]);
    float m=s[1]/n, den=max(0.f,s[2]/n-m*m)+.1f;
    for(int j=0;j<D;++j){
        float a=s[j+4]/n;
        float b=(s[j+4+D]/n-m*a)/den;
        line[j]=s[0]>.5f?a-m*b:0.f;
        line[D+j]=s[0]>.5f?b:0.f;
    }
}

inline float2 route(device const float *s, thread const float *l, thread const float *r){
    float aa=0.f,ab=0.f,bb=0.f,av=0.f,bv=0.f;
    for(int j=0;j<D;j++){
        float a=l[j], b=l[D+j], c=r[j], f=r[D+j];
        float t=s[0]*a+s[1]*b,u=s[1]*a+s[2]*b;
        aa+=a*t+b*u; ab+=c*t+f*u;
        bb+=s[0]*c*c+2.f*s[1]*c*f+s[2]*f*f;
        av+=a*s[4+j]+b*s[4+D+j]; bv+=c*s[4+j]+f*s[4+D+j];
    }
    float reg=.075f*(s[3]+aa+bb+1.e-6f);
    aa+=reg; bb+=reg;
    av-=.02f*s[3]; bv-=.02f*s[3];
    float det=aa*bb-ab*ab;
    float x=(av*bb-ab*bv)/det, y=(aa*bv-ab*av)/det;
    if(x<0.f || y<0.f){
        x=max(0.f,av/aa); y=max(0.f,bv/bb);
        if(x*av>=y*bv)y=0.f; else x=0.f;
    }
    if(x+y>1.f){
        x=clamp((av-bv+bb-ab)/(aa+bb-2.f*ab),0.f,1.f);
        y=1.f-x;
    }
    return float2(x,y);
}

kernel void combine(device const float *z,device const float *summary,device const float *allstats,
                    device const float *strength,device float *out,uint index [[thread_position_in_grid]]) {
    const int h=index%H,block=index/H,g=block%G,b=block/G;
    float local[L],far[L],l[2*D],r[2*D];
    for(int i=0;i<L;i++){
        int addr=(2*block*H+h)*L+i;
        float left=0.f,right=0.f;
        if(g>0)left=summary[addr-2*H*L]+summary[addr-H*L];
        if(g<G-1)right=summary[addr+2*H*L]+summary[addr+3*H*L];
        local[i]=left+right;
        far[i]=allstats[(b*H+h)*L+i]-local[i]-(summary[addr]+summary[addr+H*L]);
    }
    regress(local,l);regress(far,r);
    for(int f=0;f<2;f++){
        float2 w=float2(.5f);
        if(strength[h]!=0.f)
            w+=strength[h]*(route(summary+((2*block+1-f)*H+h)*L,l,r)-.5f);
        for(int p=0;p<P;p++) {
            int row=(2*block*P+2*p+f)*H+h;
            float key=tanh(z[row*(D+1)]);
            for(int d=0;d<D;d++)
                out[row*D+d]=w.x*(l[d]+key*l[D+d])+w.y*(r[d]+key*r[D+d]);
        }
    }
}
