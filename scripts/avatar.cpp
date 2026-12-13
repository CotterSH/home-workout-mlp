#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
using namespace std;
struct V {
 float x,y,z;
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(float b)const{return {x*b,y*b,z*b};}
 float dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 float norm()const{return sqrtf(dot(*this));}
 V unit()const{return *this*(1.f/max(.0001f,norm()));}
};
float sat(float a){return min(1.f,max(0.f,a));}
V mix(V a,V b,float f){return a+(b-a)*f;}
V white={255,255,255};
extern "C" void avatar(unsigned char* pix,int w,int h,int stride,V* p,float size,float floorY){
 static thread_local vector<float> depth;
 depth.assign(w*h,-10000.f);
 auto shadow=[&](float cx,float cy,float rx,float ry,float power){
  for(int y=max(0,int(cy-2*ry));y<min(h,int(cy+2*ry));y++){
   float dy=(y-cy)/ry;
   for(int x=max(0,int(cx-2*rx));x<min(w,int(cx+2*rx));x++){
    float dx=(x-cx)/rx,alpha=power*expf(-dx*dx-dy*dy);
    unsigned char* dst=pix+y*stride+3*x;
    dst[0]-=alpha*(dst[0]-45);dst[1]-=alpha*(dst[1]-84);dst[2]-=alpha*(dst[2]-150);
   }
  }
 };
 V pelvis=(p[23]+p[24])*.5f,shoulder=(p[11]+p[12])*.5f,head=(p[7]+p[8])*.5f;
 shadow(pelvis.x,floorY,.44f*size,.055f*size,.13f);
 for(int i:{31,32,15,16,25,26}){
  float d=fabsf(p[i].y-floorY)/size;
  if(d<.36f)shadow(p[i].x,p[i].y+size*.041f,size*.16f,size*.028f,.22f*expf(-d*10.f));
 }
 auto limb=[&](V a,V b,float r,float rb,V col){
  r*=size;rb*=size;
  V d=b-a;
  float radius=max(r,rb)+1.f;
  float dr=rb-r;
  float length2=d.x*d.x+d.y*d.y-dr*dr;
  int x0=max(0,int(min(a.x,b.x)-radius)),x1=min(w,int(max(a.x,b.x)+radius));
  int y0=max(0,int(min(a.y,b.y)-radius)),y1=min(h,int(max(a.y,b.y)+radius));
  for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
    float px=x-a.x,py=y-a.y;
    float dot=px*d.x+py*d.y+r*dr;
    float t=0;
    if(length2>.001f){
     float half2=r*r-px*px-py*py+dot*dot/length2;
     if(half2<0)continue;
     t=sat((dot+d.z*sqrtf(half2*length2/(length2+d.z*d.z)))/length2);
    }else if(b.z+rb>a.z+r)t=1;
    float rad=r+dr*t,nx=px-t*d.x,ny=py-t*d.y,root=rad*rad-nx*nx-ny*ny;
    if(root<=0)continue;
    float dz=sqrtf(root),z=a.z+t*d.z+dz;
    float& zbuf=depth[y*w+x];if(z<zbuf)continue;
    V n={nx/rad,ny/rad,dz/rad};
    float l=n.dot({-.43f,-.75f,.5f}),reflection=sat(n.dot({-.26f,-.45f,.852f}));
    float m=reflection*reflection;m*=m;m*=m;
    float gloss=m*m*.16f+m*.16f;
    float rim=sat(1-n.z);rim=rim*rim*(.09f+.24f*sat(n.x-n.y));
    V color=mix(col*max(.54f,.76f+.29f*l),white,sat(gloss+rim+.085f*sat(l)));
    if(zbuf>-999.f && z-zbuf<size*.022f)color=color*(.88f+.12f*sat((z-zbuf)/(.022f*size)));
    unsigned char* dst=pix+y*stride+x*3;float aa=sat(root/(1.8f*rad));
    dst[0]=min(255.f,dst[0]+aa*(color.x-dst[0]));dst[1]=min(255.f,dst[1]+aa*(color.y-dst[1]));dst[2]=min(255.f,dst[2]+aa*(color.z-dst[2]));
    zbuf=z;
  }
 };
 V shirt={51,135,255},pants={45,83,173},skin={143,199,255},shoe={189,218,255};
 for(int side=0;side<2;side++){
  V hip=p[23+side],knee=p[25+side],heel=p[27+side],toe=p[31+side];
  limb(hip,knee,.084,.060,pants);
  limb(knee,heel,.060,.045,pants);
  limb(heel,toe,.056,.046,shoe);
 }
 limb(p[23],p[24],.083,.083,pants);
 limb(shoulder,head,.061,.061,skin);
 V up=(shoulder-pelvis).unit();
 V mid=pelvis+up*.086f,neck=shoulder-up*.049f;
 limb(mid,neck,.128,.149,shirt);
 for(int s=0;s<2;s++){
  V sh=p[11+s],e=p[13+s],wrist=p[15+s];
  limb(neck,sh,.111,.071,shirt);
  limb(sh,e,.066,.051,shirt);
  limb(e,wrist,.051,.041,skin);
  limb(sh,mix(sh,e,.44f),.070,.062,shirt);
  limb(wrist,mix(wrist,p[19+s],.57f),.056,.052,skin);
 }
 V center=mix(head,p[0],.24f);
 limb(center-up*.013f,center+up*.014f,.127,.127,skin);
}
