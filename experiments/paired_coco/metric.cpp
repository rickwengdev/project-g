// COCO bounding-box assignment and weighted 101-point interpolation.
// Predictions arrive in descending score order within each photograph.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" int assign_boxes(int n, int nd, int ng, const int *ds, const int *gs,
                            const double *pred, const double *gt, double threshold,
                            int8_t *state) {
    if(n<1||ds[0]!=0||gs[0]!=0||ds[n]!=nd||gs[n]!=ng) return 1;
    std::vector<unsigned char> used(ng,0);
    for(int i=0;i<n;++i) {
        if(ds[i+1]<ds[i]||gs[i+1]<gs[i]||ds[i+1]>nd||gs[i+1]>ng||ds[i+1]-ds[i]>100) return 2;
        for(int j=ds[i];j<ds[i+1];++j) {
            auto p=pred+6*j;
            double a=p[2]*p[3];
            int winner=-1; bool crowd=false;
            double best=threshold;
            for(int h=gs[i];h<gs[i+1];++h) {
                auto q=gt+6*h;
                if(used[h]||p[5]!=q[4]) continue;
                const bool ignored=q[5]!=0;
                if(winner>=0&&!crowd&&ignored) continue;
                double w=std::min(p[0]+p[2],q[0]+q[2])-std::max(p[0],q[0]);
                double t=std::min(p[1]+p[3],q[1]+q[3])-std::max(p[1],q[1]);
                if(w<=0.||t<=0.) continue;
                double overlap=w*t;
                double iou=overlap/(ignored?a:a+q[2]*q[3]-overlap);
                if(iou<threshold) continue;
                if(winner<0 || (crowd&&!ignored) || iou>=best) {
                    winner=h; crowd=ignored; best=iou;
                }
            }
            if(winner>=0&&!crowd) used[winner]=1;
            state[j]=winner<0?0:crowd?-1:1;
        }
    }
    return 0;
}

extern "C" int integrate_ap(int n,int nd,int ng,int reps,const int *didx,
              const int8_t *state,const int *gidx,const double *grid,const double *weights,double *out) {
    // One category; include false positives in between true positives. Only
    // hit positions can be maxima in a right-hand precision envelope.
    if(n<1||nd<0||ng<=0||reps<=0) return 1;
    for(int i=0;i<nd;++i) if(didx[i]<0||didx[i]>=n||state[i]<-1||state[i]>1) return 2;
    for(int i=0;i<ng;++i) if(gidx[i]<0||gidx[i]>=n) return 3;
    std::vector<double> rc(ng),pr(ng);
    for(int r=0;r<reps;++r) {
        auto w=weights+r*n;
        double mass=0.,total=0.,hit=0.;
        for(int i=0;i<ng;++i) mass+=w[gidx[i]];
        if(!(mass>0.)) return 4;
        int h=0;
        for(int j=0;j<nd;++j) {
            if(state[j]<0) continue;
            const double v=w[didx[j]];
            total+=v;
            if(state[j]) {
                if(h>=ng) return 5;
                hit+=v;
                rc[h]=hit/mass;
                pr[h]=hit/total;
                ++h;
            }
        }
        if(h==ng) rc[h-1]=1.;
        for(int j=h-2;j>=0;--j) pr[j]=std::max(pr[j],pr[j+1]);
        double sum=0.;
        int j=0;
        for(int k=0;k<101;++k) {
            while(j<h && rc[j]<grid[k]) ++j;
            if(j==h) break;
            sum+=pr[j];
        }
        out[r]=sum*(100./101.);
    }
    return 0;
}
