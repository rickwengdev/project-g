// Exact same comparison as the FP32 transfer, using one paired test weight
// vector for every model and intervention in a given trial.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int bins=1000;
struct Histogram {
    int count[bins]{}, hits[bins]{};
    double integral(int denominator) const {
        int n=0,h=0;
        for (int b=0;b<bins;++b) { n+=count[b]; h+=hits[b]; }
        double precision=0.,area=0.;
        for (int b=bins-1;b>=0 && h;--b) {
            if (hits[b]) {
                precision=std::max(precision,static_cast<double>(h)/std::max(n,1));
                area+=precision*hits[b];
            }
            n-=count[b]; h-=hits[b];
        }
        return 100.*area/denominator;
    }
};

inline double match(double x,double y,double x2,double y2,double area,const double *b) {
    double r=std::max(0.,std::min(x2,b[0]+b[2]+1.)-std::max(x,b[0]));
    if (r==0.) return 0.;
    double t=std::max(0.,std::min(y2,b[1]+b[3]+1.)-std::max(y,b[1]));
    double overlap=r*t;
    return overlap/std::max(area+(b[2]+1.)*(b[3]+1.)-overlap,1.e-12);
}
}

extern "C" int evaluate(
    int examples,int trials,int replicates,int arms,const int* pidx,const int* tidx,
    const double* truth,const int* valid,const float* candidates,const int* slot,
    const int* weights,const double* motion,double* totals) {
    if (examples<1 || replicates<1 || trials<1 || arms<1) return 1;
    const int L=tidx[examples];
    std::vector<int> mass(examples,0),den(replicates);
    for(int j=0;j<examples;++j)
        for(int b=tidx[j];b<tidx[j+1];++b) mass[j]+=valid[b];
    std::vector<Histogram> stats(2*replicates);
    std::vector<uint8_t> consumed(L);
    for(int i=0;i<trials;++i) {
        const int *w=weights+i*examples*replicates;
        for(int r=0;r<replicates;++r) {
            den[r]=0;
            for(int j=0;j<examples;++j) den[r]+=w[r*examples+j]*mass[j];
            if (!den[r]) return 2;
        }
        for(int a=0;a<arms;++a) {
            const double* d=motion+4*(i*arms+a);
            std::fill(stats.begin(),stats.end(),Histogram{});
            std::fill(consumed.begin(),consumed.end(),0);
            for(int j=0;j<examples;++j) {
                for(int p=pidx[j];p<pidx[j+1];++p) {
                    const float* point=candidates+4*p;
                    const double u=point[2],v=point[3];
                    const double sx=u*d[2],sy=v*d[3];
                    const double x=static_cast<float>(point[0]+u*d[0]+.5*(u-sx));
                    const double y=static_cast<float>(point[1]+v*d[1]+.5*(v-sy));
                    const double right=x+static_cast<float>(sx)+1.;
                    const double bottom=y+static_cast<float>(sy)+1.;
                    const double area=(right-x)*(bottom-y);
                    int jstar=-1;
                    double best=0.;
                    for(int b=tidx[j];b<tidx[j+1];++b) {
                        const double iou=match(x,y,right,bottom,area,truth+4*b);
                        if(iou>best){best=iou;jstar=b;}
                    }
                    for (int k=0;k<2;++k) {
                        const bool ok=best>=(k==0?.50:.75);
                        if(ok && !valid[jstar]) continue;
                        const bool first=ok && !(consumed[jstar]&(1<<k));
                        if(first) consumed[jstar]|=1<<k;
                        for(int r=0;r<replicates;++r) {
                            auto& h=stats[r*2+k];
                            int amount=w[r*examples+j];
                            h.count[slot[p]]+=amount;
                            if(first)h.hits[slot[p]]+=amount;
                        }
                    }
                }
            }
            for(int j=0;j<2*replicates;++j)
                totals[((i*arms+a)*replicates)*2+j]=stats[j].integral(den[j/2]);
        }
    }
    return 0;
}
