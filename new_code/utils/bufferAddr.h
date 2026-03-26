#ifndef LLM_SIM_BUFFADDR_H
#define LLM_SIM_BUFFADDR_H

namespace LLM_SIM_BUF {
    class BaseAddr_t {
        public:
            virtual ~BaseAddr_t() = default;
            virtual bool overlaps(const BaseAddr_t& other) const = 0;
    };
    using BaseAddrPtr_t = std::shared_ptr<BaseAddr_t>;

    class ArrayAddr_t : public BaseAddr_t {
        public:
            int layer;
            int head;
            ArrayAddr_t(int layer, int head) : layer(layer), head(head) {}
            bool overlaps(const BaseAddr_t& other) const override {
                const ArrayAddr_t* o = dynamic_cast<const ArrayAddr_t*>(&other);
                return o && layer == o->layer && head == o->head;
            }
    };
    using ArrayAddrPtr_t = std::shared_ptr<ArrayAddr_t>;
}

#endif